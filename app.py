"""
App pipeline G1 — orchestration vidéo -> geste retargeté -> politique entraînée.

Lancement :
    python app.py
Puis ouvrir http://<ip-du-serveur>:5000 depuis le même réseau.

Toute la config (chemins des envs conda, dossiers de travail) est en haut de ce fichier.
Ajuste-la à ton installation avant de lancer.
"""

import json
import os
import re
import shlex
import subprocess
import threading
import time
import uuid
from datetime import datetime
from pathlib import Path

from flask import Flask, jsonify, render_template_string, request, send_file, abort

# ============================================================================
# CONFIGURATION — à adapter à ton installation
# ============================================================================

HOME = Path.home()

CONDA_BASE = HOME / "miniconda3" / "envs"
PYTHON_PHMR = CONDA_BASE / "phmr" / "bin" / "python"
PYTHON_GMR = CONDA_BASE / "gvhmr" / "bin" / "python"  # l'env conda s'appelle "gvhmr", pas "gmr"
PYTHON_MJLAB = CONDA_BASE / "unitree_rl_mjlab" / "bin" / "python"
TRAIN_BIN = CONDA_BASE / "unitree_rl_mjlab" / "bin" / "train"
PLAY_BIN = CONDA_BASE / "unitree_rl_mjlab" / "bin" / "play"
TENSORBOARD_BIN = CONDA_BASE / "unitree_rl_mjlab" / "bin" / "tensorboard"

PROMPTHMR_DIR = HOME / "PromptHMR"
GMR_DIR = HOME / "GMR"
SHIM_SCRIPT = HOME / "g1_pipeline_app" / "shim_prompthmr_to_gvhmr.py"
PKL_TO_CSV_SCRIPT = HOME / "g1_pipeline_app" / "pkl_to_csv.py"
MOTIONS_LOCAL_DIR = HOME / "motions_local"
LOGS_RSL_RL_DIR = HOME / "logs" / "rsl_rl"

JOBS_STATE_FILE = HOME / "g1_pipeline_app" / "jobs.json"
JOB_LOGS_DIR = HOME / "g1_pipeline_app" / "job_logs"
UPLOADS_DIR = HOME / "g1_pipeline_app" / "uploads"

TENSORBOARD_PORT = 6006
DEFAULT_NUM_ENVS = 4096
DEFAULT_VIDEO_LENGTH = 1100  # frames a 50Hz, ~22s

# ============================================================================

for d in (MOTIONS_LOCAL_DIR, JOB_LOGS_DIR, UPLOADS_DIR, JOB_LOGS_DIR):
    d.mkdir(parents=True, exist_ok=True)

app = Flask(__name__)

STEPS = [
    ("A2", "Extraction de pose (PromptHMR)", "phmr"),
    ("A25", "Conversion -> format GVHMR (shim)", "phmr"),
    ("A3", "Retargeting G1 (GMR)", "gvhmr"),
    ("B1", "Conversion CSV", "mjlab"),
    ("B2", "Conversion NPZ", "mjlab"),
    ("B3", "Entraînement", "mjlab"),
    ("B4", "Lecture + vidéo", "mjlab"),
]
STEP_IDS = [s[0] for s in STEPS]

# ----------------------------------------------------------------------------
# État des jobs (persisté en JSON, verrou GPU global)
# ----------------------------------------------------------------------------

_lock = threading.Lock()
_gpu_busy_job = None  # id du job qui détient actuellement le GPU (None = libre)


def _load_jobs():
    if JOBS_STATE_FILE.exists():
        return json.loads(JOBS_STATE_FILE.read_text())
    return {}


def _save_jobs(jobs):
    JOBS_STATE_FILE.write_text(json.dumps(jobs, indent=2))


def _new_job(gesture_name, video_filename):
    jobs = _load_jobs()
    job_id = uuid.uuid4().hex[:8]
    jobs[job_id] = {
        "id": job_id,
        "gesture_name": gesture_name,
        "video_filename": video_filename,
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "steps": {sid: {"status": "pending", "pid": None} for sid, _, _ in STEPS},
        "yaw_correction_deg": 0,
        "checkpoint_path": None,
        "video_path": None,
    }
    _save_jobs(jobs)
    return job_id, jobs[job_id]


def _job_log_path(job_id, step_id):
    return JOB_LOGS_DIR / f"{job_id}_{step_id}.log"


def _run_step_background(job_id, step_id, cmd, cwd=None, on_success=None):
    global _gpu_busy_job
    log_path = _job_log_path(job_id, step_id)

    jobs = _load_jobs()
    jobs[job_id]["steps"][step_id]["status"] = "running"
    _save_jobs(jobs)

    with open(log_path, "w") as logf:
        logf.write(f"$ {' '.join(shlex.quote(c) for c in cmd)}\n\n")
        logf.flush()
        try:
            proc = subprocess.Popen(
                cmd, cwd=cwd, stdout=logf, stderr=subprocess.STDOUT,
                env={**os.environ, "MUJOCO_GL": "egl"},
            )
            jobs = _load_jobs()
            jobs[job_id]["steps"][step_id]["pid"] = proc.pid
            _save_jobs(jobs)
            returncode = proc.wait()
        except Exception as e:
            logf.write(f"\n[app] Erreur au lancement : {e}\n")
            returncode = -1

    jobs = _load_jobs()
    if returncode == 0:
        jobs[job_id]["steps"][step_id]["status"] = "done"
        if on_success:
            on_success(jobs[job_id])
    else:
        jobs[job_id]["steps"][step_id]["status"] = "failed"
    jobs[job_id]["steps"][step_id]["pid"] = None
    _save_jobs(jobs)

    with _lock:
        if _gpu_busy_job == job_id:
            _gpu_busy_job = None


def _launch(job_id, step_id, cmd, cwd=None, on_success=None, gpu=True):
    global _gpu_busy_job
    with _lock:
        if gpu and _gpu_busy_job is not None and _gpu_busy_job != job_id:
            return False, f"GPU occupé par le job {_gpu_busy_job}. Attends la fin avant de lancer une nouvelle étape lourde."
        if gpu:
            _gpu_busy_job = job_id
    t = threading.Thread(
        target=_run_step_background, args=(job_id, step_id, cmd, cwd, on_success), daemon=True
    )
    t.start()
    return True, None


# ----------------------------------------------------------------------------
# Construction des commandes par étape
# ----------------------------------------------------------------------------

def _video_path(gesture_name):
    # IMPORTANT : demo_video.py nomme son dossier de sortie results/<nom_du_fichier_video>
    # (sans l'extension), PAS d'apres le dossier parent. Le fichier doit donc s'appeler
    # <gesture_name>.mp4 pour que la sortie atterrisse dans results/<gesture_name>/ et que
    # les etapes suivantes de ce pipeline retrouvent le bon dossier sans ambiguite.
    return PROMPTHMR_DIR / "data" / gesture_name / f"{gesture_name}.mp4"


def cmd_step_A2(job):
    video_path = _video_path(job["gesture_name"])
    return [str(PYTHON_PHMR), "scripts/demo_video.py",
            "--input_video", str(video_path),
            "--static_camera", "--viser_subsample", "4"]


def _shim_output_path(job):
    return PROMPTHMR_DIR / "results" / job["gesture_name"] / "prompthmr_as_gvhmr.pt"


def cmd_step_A25(job):
    results_pkl = job.get("a2_output_pkl")
    return [str(PYTHON_PHMR), str(SHIM_SCRIPT),
            "--results_pkl", str(results_pkl),
            "--output_pt", str(_shim_output_path(job))]


def cmd_step_A3(job):
    gvhmr_pt = job.get("a25_output_pt") or _shim_output_path(job)
    gmr_output = GMR_DIR / "results" / f"{job['gesture_name']}_g1_motion.pkl"
    # gvhmr_to_robot.py utilise RobotMotionViewer (rendu MuJoCo) meme sans --record_video ;
    # xvfb-run fournit un display virtuel headless (CPU only, ~3 FPS -- normal, pas bloqué).
    return ["xvfb-run", "-a", str(PYTHON_GMR), "scripts/gvhmr_to_robot.py",
            "--gvhmr_pred_file", str(gvhmr_pt),
            "--robot", "unitree_g1",
            "--save_path", str(gmr_output),
            "--record_video",
            "--rate_limit"]


def cmd_step_B1(job):
    pkl_path = job.get("gmr_output_pkl") or (GMR_DIR / "results" / f"{job['gesture_name']}_g1_motion.pkl")
    csv_path = MOTIONS_LOCAL_DIR / f"{job['gesture_name']}.csv"
    return [str(PYTHON_MJLAB), str(PKL_TO_CSV_SCRIPT),
            "--input", str(pkl_path), "--output", str(csv_path),
            "--yaw-correction-deg", str(job.get("yaw_correction_deg", 0))]


def cmd_step_B2(job):
    csv_path = MOTIONS_LOCAL_DIR / f"{job['gesture_name']}.csv"
    return [str(PYTHON_MJLAB), "-m", "mjlab.scripts.csv_to_npz",
            "--input-file", str(csv_path), "--output-name", job["gesture_name"],
            "--input-fps", "30", "--output-fps", "50", "--render", "True"]


def cmd_step_B3(job):
    npz_path = MOTIONS_LOCAL_DIR / f"{job['gesture_name']}.npz"
    # chemin complet obligatoire : le sous-processus n'a pas l'env conda "activé"
    # (train/play sont des scripts d'entree installes dans envs/unitree_rl_mjlab/bin)
    return [str(TRAIN_BIN), "Mjlab-Tracking-Flat-Unitree-G1",
            "--env.commands.motion.motion-file", str(npz_path),
            "--env.scene.num-envs", str(job.get("num_envs", DEFAULT_NUM_ENVS)),
            "--agent.logger", "tensorboard"]


def cmd_step_B4(job):
    npz_path = MOTIONS_LOCAL_DIR / f"{job['gesture_name']}.npz"
    ckpt = job.get("checkpoint_path")
    return [str(PLAY_BIN), "Mjlab-Tracking-Flat-Unitree-G1",
            "--checkpoint-file", str(ckpt),
            "--motion-file", str(npz_path),
            "--video", "True",
            "--video-length", str(job.get("video_length", DEFAULT_VIDEO_LENGTH))]


STEP_BUILDERS = {"A2": cmd_step_A2, "A25": cmd_step_A25, "A3": cmd_step_A3,
                  "B1": cmd_step_B1, "B2": cmd_step_B2, "B3": cmd_step_B3, "B4": cmd_step_B4}


def _find_latest_file(search_dir, pattern, newer_than=None):
    if not search_dir.exists():
        return None
    candidates = list(search_dir.rglob(pattern))
    if newer_than is not None:
        candidates = [c for c in candidates if c.stat().st_mtime >= newer_than]
    if not candidates:
        return None
    return max(candidates, key=lambda p: p.stat().st_mtime)


def _find_latest_npz(gesture_name):
    """csv_to_npz sauvegarde en /tmp/motion.npz ; on le copie vers un nom stable."""
    tmp_npz = Path("/tmp/motion.npz")
    if tmp_npz.exists():
        dest = MOTIONS_LOCAL_DIR / f"{gesture_name}.npz"
        dest.write_bytes(tmp_npz.read_bytes())
        return dest
    return None


def _find_latest_checkpoint():
    if not LOGS_RSL_RL_DIR.exists():
        return None
    run_dirs = sorted(
        (d for d in (LOGS_RSL_RL_DIR / "g1_tracking").glob("*") if d.is_dir()),
        key=lambda d: d.stat().st_mtime, reverse=True,
    ) if (LOGS_RSL_RL_DIR / "g1_tracking").exists() else []
    if not run_dirs:
        return None
    latest_run = run_dirs[0]
    ckpts = sorted(latest_run.glob("model_*.pt"),
                    key=lambda p: int(re.search(r"model_(\d+)\.pt", p.name).group(1)))
    return ckpts[-1] if ckpts else None


def _find_latest_video(run_dir_hint=None):
    search_dir = LOGS_RSL_RL_DIR / "g1_tracking"
    if not search_dir.exists():
        return None
    vids = sorted(search_dir.rglob("*.mp4"), key=lambda p: p.stat().st_mtime, reverse=True)
    return vids[0] if vids else None


def _estimate_progress(text):
    """Cherche un indicateur de progression dans les dernières lignes du log
    (style tqdm 'NN%|' en priorité, sinon un motif 'X/Y')."""
    if not text:
        return None
    tail = "\n".join(text.strip().splitlines()[-40:])

    pct_matches = re.findall(r'(\d{1,3})%\|', tail)
    if pct_matches:
        return min(100, int(pct_matches[-1]))

    frac_matches = re.findall(r'(?:iteration|frame|step)\D{0,10}(\d+)\s*/\s*(\d+)', tail, re.IGNORECASE)
    if not frac_matches:
        frac_matches = re.findall(r'(\d+)\s*/\s*(\d+)', tail)
    if frac_matches:
        num, den = frac_matches[-1]
        num, den = int(num), int(den)
        if den > 0:
            return min(100, round(num / den * 100))
    return None


def _augment_job_with_progress(job):
    for step_id, step_state in job["steps"].items():
        if step_state["status"] == "running":
            log_path = _job_log_path(job["id"], step_id)
            if log_path.exists():
                step_state["progress"] = _estimate_progress(log_path.read_text(errors="replace"))
            else:
                step_state["progress"] = None
        elif step_state["status"] == "done":
            step_state["progress"] = 100
        else:
            step_state["progress"] = None
    return job


# ----------------------------------------------------------------------------
# Routes API
# ----------------------------------------------------------------------------

@app.route("/api/jobs", methods=["GET"])
def api_list_jobs():
    jobs = _load_jobs()
    augmented = [_augment_job_with_progress(dict(j, steps={k: dict(v) for k, v in j["steps"].items()}))
                 for j in jobs.values()]
    return jsonify(augmented[::-1])


@app.route("/api/jobs", methods=["POST"])
def api_create_job():
    gesture_name = request.form.get("gesture_name", "").strip()
    gesture_name = re.sub(r"[^a-zA-Z0-9_-]", "_", gesture_name)
    if not gesture_name:
        return jsonify({"error": "Nom de geste requis"}), 400

    video_file = request.files.get("video")
    video_filename = None
    if video_file and video_file.filename:
        video_dir = PROMPTHMR_DIR / "data" / gesture_name
        video_dir.mkdir(parents=True, exist_ok=True)
        target = _video_path(gesture_name)
        video_file.save(str(target))
        video_filename = target.name

    job_id, job = _new_job(gesture_name, video_filename)
    return jsonify(job)


@app.route("/api/jobs/<job_id>/run/<step_id>", methods=["POST"])
def api_run_step(job_id, step_id):
    jobs = _load_jobs()
    job = jobs.get(job_id)
    if not job:
        abort(404)
    if step_id not in STEP_BUILDERS:
        return jsonify({"error": "Étape inconnue"}), 400

    body = request.get_json(silent=True) or {}
    if "yaw_correction_deg" in body:
        job["yaw_correction_deg"] = body["yaw_correction_deg"]
        jobs[job_id] = job
        _save_jobs(jobs)
    if "num_envs" in body:
        job["num_envs"] = body["num_envs"]
    if "checkpoint_path" in body:
        job["checkpoint_path"] = body["checkpoint_path"]
    if "video_length" in body:
        job["video_length"] = body["video_length"]
    jobs[job_id] = job
    _save_jobs(jobs)

    step_start_time = time.time()
    cwd = {"A2": str(PROMPTHMR_DIR), "A25": str(PROMPTHMR_DIR), "A3": str(GMR_DIR)}.get(step_id)
    cmd = STEP_BUILDERS[step_id](job)

    on_success = None
    if step_id == "A2":
        def on_success(j):
            # demo_video.py écrit results/<nom_du_geste>/results.pkl (le fichier video est
            # nommé <gesture_name>.mp4, voir _video_path) -- on prend le plus recent créé
            # depuis le lancement de cette étape, par sécurité si le dossier existait deja.
            pkl = _find_latest_file(PROMPTHMR_DIR / "results", "results.pkl", newer_than=step_start_time)
            if pkl:
                j["a2_output_pkl"] = str(pkl)
    if step_id == "A25":
        def on_success(j):
            shim_out = _shim_output_path(j)
            if shim_out.exists():
                j["a25_output_pt"] = str(shim_out)
    if step_id == "A3":
        def on_success(j):
            gmr_output = GMR_DIR / "results" / f"{j['gesture_name']}_g1_motion.pkl"
            if gmr_output.exists():
                j["gmr_output_pkl"] = str(gmr_output)
            else:
                pkl = _find_latest_file(GMR_DIR / "results", "*.pkl", newer_than=step_start_time)
                if pkl:
                    j["gmr_output_pkl"] = str(pkl)
    if step_id == "B2":
        def on_success(j):
            npz = _find_latest_npz(j["gesture_name"])
            if npz:
                j["npz_path"] = str(npz)
    if step_id == "B3":
        def on_success(j):
            ckpt = _find_latest_checkpoint()
            if ckpt:
                j["checkpoint_path"] = str(ckpt)
    if step_id == "B4":
        def on_success(j):
            vid = _find_latest_video()
            if vid:
                j["video_path"] = str(vid)

    gpu = step_id in ("B2", "B3", "B4")
    ok, err = _launch(job_id, step_id, cmd, cwd=cwd, on_success=on_success, gpu=gpu)
    if not ok:
        return jsonify({"error": err}), 409
    return jsonify({"status": "started"})


@app.route("/api/jobs/<job_id>/log/<step_id>", methods=["GET"])
def api_job_log(job_id, step_id):
    log_path = _job_log_path(job_id, step_id)
    if not log_path.exists():
        return jsonify({"log": ""})
    text = log_path.read_text(errors="replace")
    lines = text.splitlines()
    tail = "\n".join(lines[-300:])
    return jsonify({"log": tail})


@app.route("/api/gpu-status", methods=["GET"])
def api_gpu_status():
    return jsonify({"busy_job": _gpu_busy_job})


@app.route("/api/tensorboard/start", methods=["POST"])
def api_tensorboard_start():
    # Vérifie si déjà lancé (best-effort, pas de PID tracking dédié)
    try:
        subprocess.run(["pgrep", "-f", f"tensorboard.*{TENSORBOARD_PORT}"],
                        check=True, capture_output=True)
        return jsonify({"status": "already_running", "port": TENSORBOARD_PORT})
    except subprocess.CalledProcessError:
        pass
    subprocess.Popen(
        [str(TENSORBOARD_BIN), "--logdir", str(LOGS_RSL_RL_DIR),
         "--port", str(TENSORBOARD_PORT), "--host", "0.0.0.0"],
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    )
    time.sleep(1)
    return jsonify({"status": "started", "port": TENSORBOARD_PORT})


@app.route("/api/video/<job_id>")
def api_video(job_id):
    jobs = _load_jobs()
    job = jobs.get(job_id)
    if not job or not job.get("video_path"):
        abort(404)
    return send_file(job["video_path"])


@app.route("/api/checkpoints", methods=["GET"])
def api_checkpoints():
    """Liste tous les checkpoints disponibles, pour choisir lequel lire dans B4."""
    results = []
    run_root = LOGS_RSL_RL_DIR / "g1_tracking"
    if run_root.exists():
        for run_dir in sorted(run_root.glob("*"), reverse=True):
            for ckpt in sorted(run_dir.glob("model_*.pt")):
                results.append(str(ckpt))
    return jsonify(results)


# ----------------------------------------------------------------------------
# Page principale
# ----------------------------------------------------------------------------

@app.route("/")
def index():
    return render_template_string(INDEX_HTML, steps=STEPS, tb_port=TENSORBOARD_PORT)


INDEX_HTML = open(Path(__file__).parent / "templates" / "index.html").read()


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=False, threaded=True)
