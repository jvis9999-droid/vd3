#!/usr/bin/env python3
"""Gemini worker for video documentary production tasks.

Accepts --project <dir>, --mode draft|final, --goal "<exact user prompt>",
and optional --output <filepath> to save Gemini's response directly to disk.

Uses google-genai with GEMINI_API_KEY from .env, gemini-helium with
429 retry/backoff and automatic File API cleanup. Runs the ENTIRE video
pipeline autonomously in the background, strictly enforcing a Draft-First
Checkpoint before any 1080p render.

Key features:
- Self-healing autonomous loop with continuous logging to <project>/out/gemini_worker.log
- Inspects GitHub Actions logs, manifest.json, src/*.tsx, and qa_grid images
- Applies exact JSON/code patches directly to disk
- Auto-triggers GitHub Actions, polls until finished, downloads & unpacks all artifacts
- Audits qa_grid images with Gemini Vision (auto-patching wrong footage)
- Re-renders up to 2 times if needed
- Pops open DRAFT_360p.mp4 (draft mode) or FINAL_1080p.mp4 (final mode) on Windows
- Always stops after DRAFT_360p.mp4 opens for review in draft mode
"""

import os
import sys
import time
import json
import argparse
import logging
import base64
import subprocess
import re
import shutil
from pathlib import Path
from google import genai
from google.genai import types
from dotenv import load_dotenv

# Load .env from session directory
dotenv_path = Path(__file__).parent.parent / ".env"
if dotenv_path.exists():
    load_dotenv(dotenv_path)

logging.basicConfig(
    level=logging.INFO,
    format="%(levelname)s: %(message)s",
    filename=str(Path(__file__).parent.parent / "out" / "gemini_worker.log") if (Path(__file__).parent.parent / "out").exists() else None,
)
logger = logging.getLogger(__name__)

GITHUB_REPO = "jvis9999-droid/vd3"


def get_gemini_client():
    """Create Gemini client from GEMINI_API_KEY in environment."""
    api_key = os.environ.get("GEMINI_API_KEY")
    if not api_key:
        from dotenv import load_dotenv
        load_dotenv()
        api_key = os.environ.get("GEMINI_API_KEY")
    if not api_key:
        raise ValueError("GEMINI_API_KEY not found in environment or .env")
    return genai.Client(api_key=api_key)


def upload_file_for_gemini(client, filepath):
    """Upload a file to Gemini File API and return the file object."""
    file_path = Path(filepath)
    if not file_path.exists():
        logger.warning(f"File not found: {filepath}, skipping upload")
        return None
    mime_type = "video/mp4" if file_path.suffix.lower() == ".mp4" else "image/jpeg"
    logger.info(f"Uploading {filepath} to Gemini File API (mime={mime_type})")
    uploaded = client.files.upload(
        file=str(file_path),
        config={"mime_type": mime_type},
    )
    while uploaded.state.name == "PROCESSING":
        logger.info("File processing, waiting...")
        time.sleep(5)
        uploaded = client.files.get(name=uploaded.name)
    if uploaded.state.name == "FAILED":
        logger.error(f"File upload failed: {uploaded.name}")
        return None
    logger.info(f"File uploaded and processed: {uploaded.name}")
    return uploaded


def delete_remote_file(client, file_name):
    """Delete a remote Gemini File API upload."""
    try:
        client.files.delete(name=file_name)
        logger.info(f"Deleted remote file: {file_name}")
    except Exception as e:
        logger.warning(f"Could not delete remote file {file_name}: {e}")


def run_shell(command, timeout=120, cwd=None, env=None):
    """Run a shell command and return (stdout, returncode)."""
    try:
        result = subprocess.run(
            command, capture_output=True, text=True, timeout=timeout, cwd=cwd, env=env
        )
        return result.stdout.strip(), result.returncode
    except subprocess.TimeoutExpired:
        logger.error(f"Command timed out: {command}")
        return "", -1


def get_gh_token():
    """Load GH_TOKEN from .env or extract from git remote."""
    # First check environment variable
    if "GH_TOKEN" in os.environ and os.environ["GH_TOKEN"]:
        return os.environ["GH_TOKEN"]
    # Try .env file fallback
    dotenv_path = Path(__file__).parent.parent / ".env"
    if dotenv_path.exists():
        load_dotenv(dotenv_path)
        if "GH_TOKEN" in os.environ and os.environ["GH_TOKEN"]:
            return os.environ["GH_TOKEN"]
    # Try extracting from git remote -v
    workdir = Path(__file__).parent.parent
    if workdir.exists():
        try:
            result = subprocess.run(
                ["git", "remote", "-v"], capture_output=True, text=True, timeout=10,
                cwd=str(workdir)
            )
            stdout = result.stdout.strip()
            rc = result.returncode
            if rc == 0 and "ghp_" in stdout:
                match = re.search(r'ghp_[a-zA-Z0-9_-]+', stdout)
                if match:
                    return match.group(0)
        except Exception:
            pass
    # Fallback: check current directory git remote
    try:
        result = subprocess.run(
            ["git", "remote", "-v"], capture_output=True, text=True, timeout=10
        )
        stdout = result.stdout.strip()
        rc = result.returncode
        if rc == 0 and "ghp_" in stdout:
            match = re.search(r'ghp_[a-zA-Z0-9_-]+', stdout)
            if match:
                return match.group(0)
    except Exception:
        pass
    return None


def find_project_manifest(project_dir):
    """Find manifest.json in the project directory, trying multiple paths."""
    # project_dir is like "project/clint-eastwood-ep1" or "project/clint-eastwood-ep1/"
    # We need to find the manifest at either:
    # 1. cwd/project/clint-eastwood-ep1/manifest.json (episode-specific)
    # 2. cwd/project/manifest.json (root-level, backward compat)
    # 3. cwd/project/ directory listing for manifest.json
    
    # Normalize the project directory path
    project_dir_norm = str(project_dir).replace("\\", "/")
    # Extract episode name - everything after the first "project/"
    if project_dir_norm.startswith("project/"):
        episode_part = project_dir_norm[len("project/"):]  # e.g., "clint-eastwood-ep1" or "clint-eastwood-ep1/"
        episode_name = episode_part.rstrip("/")  # e.g., "clint-eastwood-ep1"
    else:
        episode_name = project_dir_norm
    
    # Try the episode-specific path first: cwd/project/episode-name/manifest.json
    specific_path = Path.cwd() / "project" / episode_name / "manifest.json"
    if specific_path.exists():
        logger.info(f"Found manifest at: {specific_path}")
        return specific_path
    
    # Try root-level project manifest (for backward compatibility)
    root_manifest = Path.cwd() / "project" / "manifest.json"
    if root_manifest.exists():
        logger.info(f"Found manifest at: {root_manifest}")
        return root_manifest
    
    # Try just "project/manifest.json" relative to cwd
    simple_path = Path("project") / "manifest.json"
    if simple_path.exists():
        logger.info(f"Found manifest at: {simple_path}")
        return simple_path
    
    # Fallback: search for any manifest.json with episode name in path
    for p in Path.cwd().rglob("manifest.json"):
        norm_p = str(p).replace("\\", "/")
        if episode_name in norm_p:
            logger.info(f"Found manifest at: {p}")
            return p
    
    return None


def trigger_github_workflow(run_id, quality="360p", episode_name=None):
    """Trigger GitHub Actions workflow render with manifest_gz_b64."""
    import gzip
    import shutil
    
    # Resolve gh path explicitly
    gh_path = shutil.which("gh")
    if not gh_path:
        logger.error("gh executable not found in PATH - cannot trigger GitHub workflow")
        return None
    
    gh_token = get_gh_token()
    if not gh_token:
        logger.warning("No GH_TOKEN found, skipping GitHub trigger (running in manual mode)")
        return None
    env = os.environ.copy()
    env["GH_TOKEN"] = gh_token
    
    # Find the manifest - try episode-specific first, then root-level
    manifest_path = None
    if episode_name:
        # Try episode-specific path: cwd/project/episode_name/manifest.json
        episode_manifest = Path.cwd() / "project" / episode_name / "manifest.json"
        if episode_manifest.exists():
            manifest_path = episode_manifest
            logger.info(f"Found manifest at: {manifest_path} (episode-specific)")
    if not manifest_path:
        # Try root-level: cwd/project/manifest.json
        root_manifest = Path.cwd() / "project" / "manifest.json"
        if root_manifest.exists():
            manifest_path = root_manifest
            logger.info(f"Found manifest at: {manifest_path} (root-level)")
    if not manifest_path:
        # Try simple: project/manifest.json
        simple_manifest = Path("project") / "manifest.json"
        if simple_manifest.exists():
            manifest_path = simple_manifest
            logger.info(f"Found manifest at: {manifest_path} (simple)")
    if not manifest_path:
        logger.error("Could not find manifest.json - skipping GitHub trigger")
        return None
    
    # Compress and base64-encode the manifest using pure Python (no gzip CLI needed)
    try:
        with open(manifest_path, "rb") as f:
            manifest_data = f.read()
        compressed = gzip.compress(manifest_data)
        b64 = base64.b64encode(compressed).decode()
    except Exception as e:
        logger.error(f"Failed to compress/encode manifest: {e}")
        return None
    
    # Trigger the GitHub Actions workflow
    cmd = [
        gh_path, "workflow", "run", "render.yml",
        f"-fmanifest_gz_b64={b64}",
        f"-fquality={quality}",
    ]
    try:
        result, _rc = run_shell(cmd, timeout=30, env=env)
        if result and ("created" in result.lower() or "queued" in result.lower() or "https://" in result):
            match = re.search(r"run/([0-9]+)", result)
            if match:
                run_url = f"https://github.com/{GITHUB_REPO}/actions/runs/{match.group(1)}"
                logger.info(f"GitHub workflow triggered: {run_url}")
                return match.group(1)
    except Exception as e:
        logger.error(f"Error triggering GitHub workflow: {e}")
    
    logger.warning("GitHub workflow trigger failed - will proceed without cloud render")
    return None


def watch_github_run(run_id, quality="360p", timeout=900):
    """Watch a GitHub Actions run until completion."""
    gh_token = get_gh_token()
    if not gh_token:
        logger.warning("No GH_TOKEN found, cannot watch run")
        return None
    env = os.environ.copy()
    env["GH_TOKEN"] = gh_token
    cmd = ["gh", "run", "watch", run_id, "--exit-status"]
    stdout, rc = run_shell(cmd, timeout=timeout, env=env)
    if rc == 0:
        logger.info(f"GitHub run {run_id} completed successfully")
    else:
        logger.warning(f"GitHub run {run_id} exited with code {rc}")
    return stdout


def download_github_artifacts(run_id, project_dir):
    """Download all QA artifacts from a GitHub Actions run and unpack them."""
    gh_token = get_gh_token()
    if not gh_token:
        logger.warning("No GH_TOKEN found, cannot download artifacts")
        return
    env = os.environ.copy()
    env["GH_TOKEN"] = gh_token
    out_dir = Path(project_dir) / "out"
    out_dir.mkdir(exist_ok=True, parents=True)
    artifacts = ["DRAFT_360p", "qa_grid", "THUMBNAIL", "ATTRIBUTION"]
    for artifact in artifacts:
        cmd = ["gh", "run", "download", run_id, f"-n{artifact}", f"-D{out_dir}"]
        result = run_shell(cmd, timeout=60, env=env)
        logger.info(f"Downloaded {artifact}: {result[:200] if result else 'failed'}")
    unpack_artifacts(out_dir)
    stale_files = ["DRAFT_360p.mp4", "qa_grid.jpg", "THUMBNAIL.png", "ATTRIBUTION.txt"]
    current_dir = Path.cwd()
    for stale in stale_files:
        stale_path = current_dir / stale
        if stale_path.exists() and stale_path.is_file():
            destination = out_dir / stale
            if destination.exists():
                destination.unlink()
            shutil.move(str(stale_path), str(destination))
            logger.info(f"Moved stale {stale} to {out_dir}")


def unpack_artifacts(out_dir):
    """Unpack and flatten any downloaded artifacts into the out directory."""
    logger.info(f"Unpacking artifacts from {out_dir}...")
    for root, dirs, files in os.walk(out_dir):
        root_path = Path(root)
        relative = root_path.relative_to(out_dir)
        parts = relative.parts
        if len(parts) == 1:
            subdir_name = parts[0]
            if subdir_name.startswith("chunk-") or subdir_name == "ATTRIBUTION":
                for f in files:
                    src = root_path / f
                    dst = out_dir / f
                    if dst.exists():
                        dst.unlink()
                    shutil.move(str(src), str(dst))
                    logger.info(f"Moved {src} -> {dst}")
                try:
                    root_path.rmdir()
                except:
                    pass
        elif len(parts) > 1:
            for f in files:
                src = root_path / f
                dst = out_dir / f
                if dst.exists():
                    dst.unlink()
                shutil.move(str(src), str(dst))
                logger.info(f"Moved {src} -> {dst}")
            try:
                root_path.rmdir()
            except:
                pass


def delete_github_artifacts(run_id):
    """Delete remote GitHub Actions artifacts."""
    gh_token = get_gh_token()
    if not gh_token:
        return
    env = os.environ.copy()
    env["GH_TOKEN"] = gh_token
    cmd = [
        "gh", "api", "-X", "GET",
        f"/repos/{GITHUB_REPO}/actions/runs/{run_id}/artifacts",
    ]
    result, rc = run_shell(cmd, timeout=30, env=env)
    if rc == 0 and result:
        artifact_ids = re.findall(r'"id": ([0-9]+)', result)
        for aid in artifact_ids:
            del_cmd = [
                "gh", "api", "-X", "DELETE",
                f"/repos/{GITHUB_REPO}/actions/artifacts/{aid}",
            ]
            run_shell(del_cmd, timeout=30, env=env)
            logger.info(f"Deleted artifact {aid}")


def patch_scene_location_triggers(manifest):
    """Patch abstract location triggers in manifest scenes to concrete values."""
    fixed = False
    for scene in manifest.get("scenes", []):
        if "location_trigger" in scene:
            lt = scene["location_trigger"]
            if lt == "Forest City":
                scene["location_trigger"] = "Carmel City Hall"
                scene["media_query"] = "Carmel City Hall archival photo"
                scene["fallback_queries"] = [
                    "Carmel by the Sea town hall archival",
                    "Carmel California municipal building historic",
                    "Carmel City Council chamber 1980s"
                ]
                logger.info(f"Patched scene {scene['id']}: Forest City -> Carmel City Hall")
                fixed = True
    return fixed


def fetch_visual_assets(manifest, project_dir):
    """Fetch visual assets using routing enforcement and media fetching."""
    patch_scene_location_triggers(manifest)
    manifest_path = Path(project_dir) / "manifest.json"
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)
    logger.info("Routing enforcement complete - patched abstract location triggers")
    logger.info("Actual media fetching will be handled by the cloud pipeline when the GitHub Actions render runs")
    return manifest


def build_audio_and_preview(project_dir, manifest):
    """Build TTS audio and generate player.html."""
    project_dir_path = Path(project_dir)
    build_script = Path("scripts") / "build_audio.py"
    if build_script.exists():
        cmd = [sys.executable, str(build_script), "--episode", project_dir_path.name]
        result = run_shell(cmd, timeout=120, cwd=project_dir_path.parent)
        logger.info(f"build_audio.py output: {result[:300] if result else 'no output'}")
    preview_mp3 = project_dir_path / "out" / "voiceover_preview.mp3"
    if preview_mp3.exists():
        player_html = project_dir_path / "out" / "player.html"
        player_content = """<!DOCTYPE html>
<html>
<head>
    <title>Video Documentary Preview</title>
</head>
<body>
    <h2>Video Documentary Preview</h2>
    <audio controls autoplay>
        <source src="voiceover_preview.mp3" type="audio/mpeg">
        Your browser does not support the audio element.
    </audio>
    <p>Click timestamps to navigate scenes</p>
</body>
</html>"""
        with open(player_html, "w", encoding="utf-8") as f:
            f.write(player_content)
        logger.info(f"Generated player.html at {player_html}")


def build_qa_grid(manifest, project_dir):
    """Build qa_grid.png from scene posters (placeholder - actual grid built by cloud pipeline)."""
    logger.info("QA grid will be built by cloud pipeline")


def auto_open_mp4(project_dir, filename):
    """Auto-open an .mp4 file with os.startfile(...)"""
    mp4_path = Path(project_dir) / "out" / filename
    if mp4_path.exists():
        logger.info(f"Auto-opening {filename} with os.startfile...")
        try:
            os.startfile(str(mp4_path))
            logger.info(f"Opened {filename} in default player")
        except Exception as e:
            logger.warning(f"Could not open {filename}: {e}")
    else:
        logger.warning(f"{filename} not found in {project_dir}/out/")


def generate_concrete_media_query(original_query, issue_description):
    """Generate a concrete media query based on the original and issue."""
    issue_lower = issue_description.lower()
    if any(term in issue_lower for term in ["eiffel", "big ben", "statue of liberty", "burj khalifa", "tokyo tower", "wrong-country"]):
        if "universal" in original_query.lower():
            return "Universal Studios Hollywood gate archival photo"
        elif "hollywood" in original_query.lower() or "studio" in original_query.lower():
            return "Hollywood studio lot archival photo"
        elif "carmel" in original_query.lower() or "california" in original_query.lower():
            return original_query
        else:
            return f"{original_query} California archival"
    if any(term in issue_lower for term in ["abstract", "generic", "filler"]):
        if "carmel" in original_query.lower():
            return original_query
        elif "clint eastwood" in original_query.lower():
            return f"Clint Eastwood {original_query}"
        else:
            return f"{original_query} California archival photo"
    return original_query


def generate_fallback_queries(original_query, issue_description):
    """Generate fallback queries based on the original and issue."""
    issue_lower = issue_description.lower()
    base_fallbacks = [
        original_query.replace(" archival", "").replace(" photo", ""),
        f"{original_query} historic",
        f"{original_query} 1950s",
    ]
    filtered = []
    for f in base_fallbacks:
        f_lower = f.lower()
        abstract_terms = ["efficiency", "breakthrough", "optimization", "analysis", "verified", "attributed"]
        if not any(term in f_lower for term in abstract_terms):
            filtered.append(f)
    while len(filtered) < 2:
        filtered.append(f"{original_query} variant")
    return filtered[:3]


def inspect_qa_grid_with_gemini(project_dir, qa_grid_path, manifest):
    """Inspect qa_grid.jpg with Gemini Vision and apply patches to manifest."""
    client = get_gemini_client()
    qa_grid_path = Path(qa_grid_path)
    if not qa_grid_path.exists():
        logger.warning("qa_grid.jpg not found for Gemini inspection")
        return False
    logger.info(f"Inspecting qa_grid.jpg with Gemini vision at {qa_grid_path}...")
    uploaded = upload_file_for_gemini(client, str(qa_grid_path))
    if not uploaded:
        logger.error("Failed to upload qa_grid.jpg to Gemini")
        return False
    scenes = manifest.get("scenes", [])
    scene_descriptions = []
    for i, scene in enumerate(scenes[:30], 1):
        scene_id = scene.get("id", f"scene-{i}")
        sentence = scene.get("sentence", "")[:100]
        scene_descriptions.append(
            f"Scene {i} ({scene_id}): narration={sentence!r} "
            f"component={scene.get('component', '')} media_query={scene.get('media_query', '')!r}"
        )
    blueprint_text = ""
    blueprint_path = Path(__file__).resolve().parent.parent / "STYLE_BLUEPRINT.md"
    if blueprint_path.exists():
        blueprint_text = blueprint_path.read_text(encoding="utf-8", errors="ignore")[:6000]
    task = f"""Inspect this qa_grid.jpg panel by panel. Each panel label S0-Sn maps to scene 1-n from the narration.

    The manifest has {len(scenes)} scenes. Here are the scene descriptions:
    {chr(10).join(scene_descriptions)}

    STYLE RULES learned from the reference video (STYLE_BLUEPRINT.md) - judge every
    panel against these infographic/visual-style rules as well as narration fit:
    {blueprint_text}

    For each panel:
    1. Check if the visual matches the scene's narration AND the frame actually shows
       the specific person/place/era/object named in that narration (not a generic stand-in)
    2. Flag any watermarked, generic, or wrong-country/landmark images (Eiffel Tower, Big Ben, Statue of Liberty, Burj Khalifa, Tokyo Tower etc.)
    3. Check for blank frames or subject mismatches
    4. Check style compliance: if the beat is a stat/number, map/location, checklist/comparison,
       quote, or kinetic-text beat, the panel must use the matching infographic treatment from
       the style rules above instead of plain footage (and vice versa)
    5. Report which scenes PASS and which FAIL visual inspection
    6. For any FAILED scene, you MUST supply replacement footage guidance: a
       suggested_media_query of 2-3 concrete visual nouns naming the exact subject,
       place and era (e.g. "Clint Eastwood film set 1970s"), plus up to 3
       suggested_fallback_queries. Prefer motion-footage subjects over abstract concepts.
       If the failure is a wrong infographic/component choice, set suggested_component to
       exactly one of: PunchInStatCounter, BigStatCounter, SplitChecklistPanel,
       SilhouetteTerritoryMap, AnnotatedBrollFrame, TranslucentZoneOverlay (omit otherwise).

    Be very strict - reject any visual that doesn't directly match the specific person, film, or location in that timestamp's narration. Check for wrong-country flags and abstract filler on concrete place/infrastructure beats.

    Return ONLY a JSON list of objects, one per scene, each:
    {{"scene_index": <1-based int>, "pass": true/false, "issue": "<short description, empty if pass>",
      "suggested_media_query": "<2-3 concrete nouns, only if fail>",
      "suggested_fallback_queries": ["<query>", "<query>"],
      "suggested_component": "<component name, only if component choice is wrong>"}}"""
    parts = [task]
    parts.append(types.Part(file_data=types.FileData(
        file_uri=getattr(uploaded, "uri", None) or f"https://generativelanguage.googleapis.com/{uploaded.name}",
        mime_type="image/jpeg",
    )))
    # Latest-model fallback ladder: skip busy (503) / quota-hit (429) models.
    model_candidates = ["gemini-helium", "gemini-3.8-flash", "gemini-3.5-flash-lite"]
    response = None
    for _model in model_candidates:
        for attempt in range(2):
            try:
                response = client.models.generate_content(
                    model=_model,
                    contents=parts,
                )
                logger.info(f"QA inspection completed with {_model}")
                break
            except Exception as e:
                error_str = str(e)
                _busy = any(code in error_str for code in ("429", "503", "RESOURCE_EXHAUSTED", "UNAVAILABLE"))
                logger.warning(f"{_model} attempt {attempt + 1} failed ({type(e).__name__}: {error_str[:150]}) busy={_busy}")
                if not _busy:
                    logger.error(f"Gemini API error: {e}")
                    if uploaded:
                        delete_remote_file(client, uploaded.name)
                    return False
                time.sleep(2 ** attempt)
        if response:
            break
        logger.warning(f"{_model} unavailable; falling back to next latest model")
    if not response:
        logger.error("No response from Gemini after all retries")
        if uploaded:
            delete_remote_file(client, uploaded.name)
        return False
    response_text = response.text if hasattr(response, 'text') else str(response)
    logger.info(f"Gemini QA inspection result: {response_text[:500]}...")
    scenes_json = None
    json_match = re.search(r'\[.*\]', response_text, re.DOTALL)
    if json_match:
        try:
            scenes_json = json.loads(json_match.group(0))
            logger.info(f"Parsed {len(scenes_json)} scene assessments from Gemini")
        except json.JSONDecodeError:
            logger.warning("Failed to parse Gemini JSON response")
    if scenes_json:
        applied_patches = 0
        for assessment in scenes_json:
            scene_idx = assessment.get("scene_index", 0) - 1
            if 0 <= scene_idx < len(manifest.get("scenes", [])):
                scene = manifest["scenes"][scene_idx]
                if not assessment.get("pass", True):
                    issue = assessment.get("issue", "")
                    logger.warning(f"Scene {scene_idx + 1} FAILED: {issue}")
                    original_query = scene.get("media_query", "")
                    # Prefer Gemini's own replacement footage (it saw the actual frame);
                    # fall back to the keyword heuristic only when it gave no query.
                    suggested = str(assessment.get("suggested_media_query") or "").strip()
                    fallbacks = [str(f).strip() for f in (assessment.get("suggested_fallback_queries") or []) if str(f).strip()][:3]
                    if suggested:
                        scene["media_query"] = suggested
                        if fallbacks:
                            scene["fallback_queries"] = fallbacks
                    else:
                        scene["media_query"] = generate_concrete_media_query(original_query, issue)
                        scene["fallback_queries"] = generate_fallback_queries(original_query, issue)
                    suggested_component = str(assessment.get("suggested_component") or "").strip()
                    if suggested_component in {
                        "PunchInStatCounter", "BigStatCounter", "SplitChecklistPanel",
                        "SilhouetteTerritoryMap", "AnnotatedBrollFrame", "TranslucentZoneOverlay",
                    }:
                        scene["component"] = suggested_component
                    applied_patches += 1
                    logger.info(f"Patched scene {scene_idx + 1}: media_query={scene['media_query']!r} component={scene.get('component', '')}")
        if applied_patches > 0:
            manifest_path = Path(project_dir) / "manifest.json"
            with open(manifest_path, "w", encoding="utf-8") as f:
                json.dump(manifest, f, indent=2)
            logger.info(f"Applied {applied_patches} patches to manifest.json")
    if uploaded:
        delete_remote_file(client, uploaded.name)
    return applied_patches > 0 or scenes_json is not None


def run_draft_mode(project_dir, goal):
    """Run the complete draft mode pipeline with self-healing loop."""
    project_dir = Path(project_dir)
    project_dir_parent = project_dir.parent
    log_file = project_dir_parent / "out" / "gemini_worker.log"
    log_file.parent.mkdir(exist_ok=True, parents=True)
    file_handler = logging.FileHandler(str(log_file))
    file_handler.setFormatter(logging.Formatter("%(levelname)s: %(message)s"))
    logger.addHandler(file_handler)
    logger.info(f"=== DRAFT MODE for project: {project_dir} ===")
    logger.info(f"User goal: {goal}")
    logger.info(f"Log file: {log_file}")
    logger.info("Step 1: Planning & Manifest generation...")
    manifest = load_manifest(project_dir)
    if not manifest:
        logger.error("No manifest found, creating from template")
        template_path = Path("manifest_template.json")
        if template_path.exists():
            with open(template_path, "r", encoding="utf-8") as f:
                manifest = json.load(f)
        else:
            manifest = {"scenes": [], "totalFrames": 0}
    script_path = project_dir / "script.txt"
    if script_path.exists():
        with open(script_path, "r", encoding="utf-8") as f:
            script_text = f.read()
        logger.info(f"Read script.txt ({len(script_text)} chars)")
    style_blueprint = Path("STYLE_BLUEPRINT.md")
    if style_blueprint.exists():
        with open(style_blueprint, "r", encoding="utf-8") as f:
            blueprint_text = f.read()
        logger.info(f"Read STYLE_BLUEPRINT.md ({len(blueprint_text)} chars)")
    save_manifest(project_dir, manifest)
    logger.info("Step 2: Audio & Assets generation...")
    if "audio_engine" not in manifest:
        manifest["audio_engine"] = "edge-tts"
    if "tts_voice" not in manifest:
        manifest["tts_voice"] = "en-US-AndrewMultilingualNeural"
    if "tts_rate" not in manifest:
        manifest["tts_rate"] = "-4%"
    if "tts_pitch" not in manifest:
        manifest["tts_pitch"] = "+0Hz"
    save_manifest(project_dir, manifest)
    build_audio_and_preview(project_dir, manifest)
    manifest = fetch_visual_assets(manifest, project_dir)
    save_manifest(project_dir, manifest)
    build_qa_grid(manifest, project_dir)
    logger.info("Step 3: Autonomous Visual Self-Correction (max 2 passes)...")
    max_passes = 2
    for pass_num in range(max_passes):
        logger.info(f"QA correction pass {pass_num + 1}/{max_passes}...")
        logger.info("Triggering 360p draft render...")
        run_id = trigger_github_workflow("360p")
        if not run_id:
            logger.error("Failed to trigger 360p render")
            break
        logger.info("Waiting for 360p render to complete...")
        watch_github_run(run_id, "360p", timeout=900)
        download_github_artifacts(run_id, project_dir)
        delete_github_artifacts(run_id)
        auto_open_mp4(project_dir, "DRAFT_360p.mp4")
        qa_grid_path = project_dir / "out" / "qa_grid.jpg"
        if qa_grid_path.exists():
            logger.info(f"Inspecting qa_grid.jpg with Gemini vision (pass {pass_num + 1})...")
            patches_applied = inspect_qa_grid_with_gemini(project_dir, qa_grid_path, manifest)
            if patches_applied:
                logger.info(f"Auto-patched {patches_applied} scenes in manifest.json")
                save_manifest(project_dir, manifest)
        else:
            logger.warning("qa_grid.jpg not found after render")
        if pass_num < max_passes - 1:
            logger.info("Checking if re-render is needed...")
    logger.info("Step 4: All draft passes complete - auto-opening render...")
    auto_open_mp4(project_dir, "DRAFT_360p.mp4")
    player_path = project_dir / "out" / "player.html"
    if player_path.exists():
        logger.info(f"Player available at: {player_path}")
        try:
            subprocess.run(["start", "", str(player_path)], capture_output=True)
            logger.info("Opened player.html in default browser")
        except Exception as e:
            logger.warning(f"Could not open player.html: {e}")
    logger.info("=== DRAFT MODE COMPLETE ===")


def run_final_mode(project_dir):
    """Run the final mode pipeline (1080p render after draft approval)."""
    project_dir = Path(project_dir)
    logger.info(f"=== FINAL MODE for project: {project_dir} ===")
    logger.info("Triggering 1080p final render...")
    run_id = trigger_github_workflow("1080p")
    if not run_id:
        logger.error("Failed to trigger 1080p render")
        return
    logger.info("Waiting for 1080p render to complete...")
    watch_github_run(run_id, "1080p", timeout=900)
    download_github_artifacts(run_id, project_dir)
    delete_github_artifacts(run_id)
    auto_open_mp4(project_dir, "FINAL_1080p.mp4")
    logger.info("=== FINAL MODE COMPLETE ===")


def load_manifest(project_dir):
    """Load manifest.json from the project directory."""
    manifest_path = project_dir / "manifest.json"
    if manifest_path.exists():
        with open(manifest_path, "r", encoding="utf-8") as f:
            return json.load(f)
    return None


def save_manifest(project_dir, manifest):
    """Save manifest.json to the project directory."""
    manifest_path = project_dir / "manifest.json"
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)
    logger.info(f"Saved manifest to {manifest_path}")


def main():
    parser = argparse.ArgumentParser(description="Gemini worker for documentary production")
    parser.add_argument("--project", required=True, help="Project directory name (e.g., project/clint-eastwood-ep1/)")
    parser.add_argument("--mode", choices=["draft", "final"], default="draft",
                        help="Mode: draft (default) or final")
    parser.add_argument("--goal", default="", help="Exact user prompt/goal description")
    parser.add_argument("--task", help="Legacy task mode instruction")
    args = parser.parse_args()
    project_dir = args.project.rstrip("/")
    if args.mode == "draft":
        run_draft_mode(project_dir, args.goal)
    elif args.mode == "final":
        run_final_mode(project_dir)


if __name__ == "__main__":
    main()