"""Connect an interactive Windows napari session to one existing Midway3 allocation."""
import base64
import json
import os
from pathlib import Path
import re
import shlex
import shutil
import socket
import subprocess
import sys
import tempfile

LOGIN = "midway3.rcc.uchicago.edu"


def worker_command(job, node, env, weights, port):
    worker = Path(__file__).with_name("rcc_cellpose.py").read_bytes()
    payload = base64.b64encode(worker).decode("ascii")
    from importlib.metadata import version
    discover = """set -e
expected=$1
shift
if [ -d /project/kosekik/avantikan/conda_envs/lipidrop_worker_4211_pkgs ] && [ "$USER" = avantikan ]; then export PYTHONPATH=/project/kosekik/avantikan/conda_envs/lipidrop_worker_4211_pkgs:${PYTHONPATH:-}; fi
requested_env=$1
requested_weights=$2
shift 2
if [ -z "$requested_env" ]; then
    py=""
    if [ -r "$HOME/.conda/environments.txt" ]; then
        while IFS= read -r prefix || [ -n "$prefix" ]; do
            if [ -x "$prefix/bin/python" ] && "$prefix/bin/python" -c 'from importlib.metadata import version; import torch,sys;sys.exit(version("cellpose")!=sys.argv[1] or not torch.cuda.is_available())' "$expected" 2>/dev/null; then
                py="$prefix/bin/python"
                break
            fi
        done < "$HOME/.conda/environments.txt"
    fi
    if [ -z "$py" ]; then echo "Could not discover a Cellpose environment. Enter its directory in Connection settings." >&2; exit 2; fi
    runner=("$py")
elif [[ "$requested_env" = /* ]]; then
    runner=("$requested_env/bin/python")
else
    runner=(conda run --no-capture-output -n "$requested_env" python)
fi
if [ -z "$requested_weights" ]; then
    for f in "$HOME/cpsam_v2" "${CELLPOSE_LOCAL_MODELS_PATH:-$HOME/.cellpose/models}/cpsam_v2"; do
        if [ -f "$f" ]; then requested_weights="$f"; break; fi
    done
fi
if [ ! -f "$requested_weights" ]; then echo "Could not find RCC weights. Enter their path in Connection settings." >&2; exit 2; fi
exec "${runner[@]}" "$@" --weights "$requested_weights"
"""
    command = shlex.join(["bash", "-c", discover, "lipiddrop", version("cellpose"), env, weights, "-u", "-c",
                          f"import base64;exec(base64.b64decode('{payload}'))", "--stdio", "--port", str(port)])
    return shlex.join(["srun", "--jobid", job, "--overlap", "-N1", "-n1", "-w", node,
                       "bash", "-lc", command])


def allocation_node(output):
    for line in output.splitlines():
        fields = line.strip().split("|")
        if len(fields) == 2:
            state, node = fields
            if state != "RUNNING":
                raise ValueError(f"Slurm job state is {state}. Connect after it starts.")
            if re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9.-]*", node):
                return node
    raise ValueError("No running single-node allocation found for this user and job ID.")


def discover_job(listing):
    running = []
    pending = []
    for line in listing.splitlines():
        fields = line.strip().split("|")
        if len(fields) != 4:
            continue
        job, state, node, resources = fields
        if not job.isdigit() or "gpu" not in resources.lower():
            continue
        if state == "RUNNING":
            running.append((job, node))
        elif state == "PENDING":
            pending.append(job)
    if len(running) == 1:
        job, node = running[0]
        return job, allocation_node(f"RUNNING|{node}")
    if running:
        ids = ", ".join(job for job, _ in running)
        raise ValueError(f"Multiple GPU jobs are running ({ids}). Choose a job ID in Connection settings.")
    if pending:
        raise ValueError(f"GPU job {', '.join(pending)} is queued. Click Connect once it starts.")
    raise ValueError("No running GPU allocation found for your account.")


def write_status(directory, **values):
    draft = directory / "state.tmp"
    dest = directory / "state.json"
    if dest.exists():
        previous = json.loads(dest.read_text(encoding="utf8"))
        previous.update(values)
        values = previous
    if values.get("hardware") and values.get("message"):
        values["message"] = values["message"].split("\nGPU hardware:")[0] + "\nGPU hardware: " + values["hardware"]
    draft.write_text(json.dumps(values), encoding="utf8")
    draft.replace(directory / "state.json")


def connect(directory, job, user, env, weights, port):
    if (job and not job.isdigit()) or not re.fullmatch(r"[A-Za-z][A-Za-z0-9_-]*", user):
        raise ValueError("Enter your numeric Slurm job ID and CNetID.")
    ssh = shutil.which("ssh")
    if not ssh:
        raise ValueError("Windows OpenSSH client is missing.")
    login = f"{user}@{LOGIN}"
    print("Authenticate to RCC in this window when prompted.", flush=True)
    filter_job = f"-j {job}" if job else "-t RUNNING,PENDING"
    # The same authenticated SSH session first queries Slurm, then execs srun.
    query = ("set -e; squeue --me -h " + filter_job + " -o '%i|%T|%N|%b'; "
             "echo LDQUEUEEND; IFS= read -r cmd; exec bash -c \"$(printf %s \"$cmd\" | base64 -d)\"")
    proc = subprocess.Popen([ssh, "-T", "-o", "ServerAliveInterval=30", login, query],
                            stdin=subprocess.PIPE, stdout=subprocess.PIPE)
    def send(data):
        proc.stdin.write(data)
        proc.stdin.flush()
    def line():
        data = proc.stdout.readline()
        if not data:
            raise EOFError("RCC session ended. Check the SSH terminal or allocation time.")
        return data.rstrip(b"\r\n")
    def responses():
        while True:
            item = line()
            if item.startswith(b"LDPROGRESS "):
                event = json.loads(item[len(b"LDPROGRESS "):])
                write_status(directory, message=f"{node} | job {job} | {event['stage']}: {event['done']}/{event['total']} ({event['percent']}%)")
                continue
            if item == b"LDEND":
                return
            if not item.startswith(b"LD "):
                raise RuntimeError("Unexpected RCC worker response.")
            yield base64.b64decode(item[3:], validate=True)
    try:
        listing = []
        while True:
            item = line()
            if item == b"LDQUEUEEND":
                break
            listing.append(item.decode(errors="replace"))
        job, node = discover_job("\n".join(listing))
        write_status(directory, job=job, node=node, message=f"Job {job} running on {node}. Loading Cellpose...")
        command = worker_command(job, node, env, weights, port)
        send(base64.b64encode(command.encode()) + b"\n")
        while True:
            item = line()
            if item.startswith(b"LDDEVICE "):
                device = json.loads(item[len(b"LDDEVICE "):])
                hardware = f"{device['name']} | {device['gib']} GiB VRAM | {device['sm']} streaming multiprocessors"
                write_status(directory, hardware=hardware, message=f"Starting GPU worker on {node}, job {job}")
                continue
            if item.startswith(b"LDREADY "):
                token = item.split()[1].decode()
                break
            print(item.decode(errors="replace"), flush=True)
        send(b"REQUEST\n" + json.dumps(dict(token=token, probe=True)).encode() + b"\n")
        if json.loads(b"".join(responses())).get("status") != "ready":
            raise RuntimeError("GPU worker probe failed")
        with socket.socket() as listener:
            listener.bind(("127.0.0.1", port))
            listener.listen(1)
            listener.settimeout(1)
            write_status(directory, message=f"GPU ready on {node} (job {job})", token=token)
            while proc.poll() is None:
                try:
                    conn, _ = listener.accept()
                except socket.timeout:
                    continue
                with conn, conn.makefile("rb") as stream:
                    header = stream.readline(16385)
                    req = json.loads(header)
                    if req.get("token") != token:
                        conn.sendall(b'{"error":"Incorrect worker token"}\n')
                        continue
                    send(b"REQUEST\n" + header)
                    reply = responses()
                    first = next(reply)
                    conn.sendall(first)
                    if json.loads(first).get("status") == "ready" and not req.get("probe"):
                        import math
                        import numpy as np
                        write_status(directory, message=f"Job {job}: transferring stack to {node}")
                        remaining = math.prod(req["shape"]) * np.dtype(req["dtype"]).itemsize
                        while remaining:
                            chunk = stream.read(min(12288, remaining))
                            if not chunk:
                                raise EOFError("Napari stack transfer interrupted")
                            proc.stdin.write(base64.b64encode(chunk) + b"\n")
                            remaining -= len(chunk)
                        proc.stdin.flush()
                        write_status(directory, message=f"Cellpose running on RCC GPU: {node}, job {job}")
                    for chunk in reply:
                        conn.sendall(chunk)
                    write_status(directory, message=f"GPU ready on {node} (job {job}); request finished")
        raise RuntimeError("GPU worker disconnected.")
    finally:
        if proc.poll() is None:
            proc.terminate()


def add_connection_controls(owner, form):
    from qtpy.QtCore import QSettings, QTimer
    from qtpy.QtWidgets import QLabel, QLineEdit, QPushButton, QCheckBox
    if hasattr(owner, "gpu_connect_btn"):
        return
    settings = QSettings("LipidDrop", "Midway3")
    job = QLineEdit()
    job.setPlaceholderText("Optional override for multiple running GPU jobs")
    user = QLineEdit(settings.value("user", ""))
    env = QLineEdit(settings.value("env", ""))
    env.setPlaceholderText("Environment name or absolute environment directory")
    weights = QLineEdit(settings.value("weights", ""))
    weights.setToolTip("Remote weights path. Relative paths start in the RCC working directory.")
    button = QPushButton("Connect to allocated GPU")
    owner.gpu_connect_btn = button
    status = QLabel("RCC GPU disconnected")
    status.setStyleSheet("font-weight: 600; color: #89dce0")
    status.setWordWrap(True)
    for title, control in (("Slurm job ID",job),("CNetID",user),("Cellpose environment",env),
                           ("RCC model weights",weights)):
        form.addRow(title, control)
    details = QCheckBox("Connection settings")
    form.addRow(details)
    def show_details(visible):
        for field in (job, user, env, weights, owner.fixed_rcc_port, owner.fixed_rcc_token):
            field.setVisible(visible)
            form.labelForField(field).setVisible(visible)
    details.toggled.connect(show_details)
    show_details(False)
    form.addRow(button)
    form.addRow(status)
    timer = QTimer(button)
    active = {}
    def poll():
        state = active["dir"] / "state.json"
        if state.exists():
            try:
                info = json.loads(state.read_text(encoding="utf8"))
            except (OSError, ValueError):
                return
            status.setText(info["message"])
            if info.get("job") and active.get("detected") != info["job"]:
                active["detected"] = info["job"]
                job.setText(info["job"])
            if info.get("token"):
                owner.fixed_rcc_token.setText(info["token"])
        if active["process"].poll() is not None:
            timer.stop()
            if not state.exists():
                status.setText("Connection closed. Click Connect to reconnect.")
            owner.fixed_rcc_token.clear()
            button.setEnabled(True)
            owner.fixed_rcc_port.setEnabled(True)
            shutil.rmtree(active["dir"], ignore_errors=True)
    def start():
        values = [c.text().strip() for c in (job,user,env,weights)]
        if values[0] == active.get("detected"):
            values[0] = ""
        if values[0] and not values[0].isdigit():
            status.setText("Enter the numeric ID of your running Slurm job.")
            return
        if not values[1]:
            details.setChecked(True)
            status.setText("Enter your CNetID once in Connection settings.")
            return
        directory = Path(tempfile.mkdtemp(prefix="lipiddrop-rcc-"))
        exe = Path(sys.executable).with_name("python.exe") if os.name=="nt" else Path(sys.executable)
        try:
            proc = subprocess.Popen([str(exe), __file__, str(directory), *values, str(owner.fixed_rcc_port.value())],
                                    creationflags=getattr(subprocess,"CREATE_NEW_CONSOLE",0))
        except OSError as exc:
            shutil.rmtree(directory, ignore_errors=True)
            status.setText(str(exc))
            return
        for key,value in zip(("user","env","weights"),values[1:]):
            settings.setValue(key,value)
        active.update(dir=directory,process=proc)
        owner.fixed_rcc_token.clear()
        owner.fixed_rcc_port.setEnabled(False)
        button.setEnabled(False)
        status.setText("Checking allocation. Complete RCC authentication in the terminal.")
        timer.start(600)
    timer.timeout.connect(poll)
    button.clicked.connect(start)


if __name__ == "__main__":
    directory = Path(sys.argv[1])
    try:
        connect(directory, *sys.argv[2:-1], int(sys.argv[-1]))
    except Exception as exc:
        write_status(directory, token="", message=f"GPU disconnected: {exc}")
        print(exc, file=sys.stderr)
        sys.exit(1)
