# shellcheck shell=bash
# Helpers for running a KeiPilot round on two machines: the Mac mini collects and evaluates on KeiSim, the RTX 3060
# PC trains and runs the KeiView jobs (plan: docs/multicam/rounds/round16p.sh, tools/twopc/README.md).
# Source it from the repository's top directory on the Mac:  . tools/twopc/twopc.sh
#
#   KEI_REMOTE      ssh host of the 3060 PC (default kei3060, ~/.ssh/config). "local": the remote is a directory on
#                   this machine (KEI_REMOTE_DIR, an absolute path), for tests without a second machine
#   KEI_REMOTE_DIR  the repository on the remote, relative to its home or absolute (default keisim)
#   KEI_TIMES       where `stage` appends the wall times (default runs/twopc/times.tsv)
#   KEI_ROUND       the round's name in the times file (default r16p)
#   KEI_POLL        seconds between polls of the remote (default 60)

: "${KEI_REMOTE:=kei3060}"
: "${KEI_REMOTE_DIR:=keisim}"
: "${KEI_TIMES:=runs/twopc/times.tsv}"
: "${KEI_ROUND:=r16p}"
: "${KEI_POLL:=60}"

twopc_log() { echo "[twopc $(date '+%m-%d %H:%M:%S')] $*" >&2; }

# rsh 'COMMAND': run a shell command line in the remote repository (one string, quoted for the remote shell)
rsh() {
  if [ "$KEI_REMOTE" = local ]; then
    (cd "$KEI_REMOTE_DIR" && bash -c "$1")
  else
    # bash -l: ~/.profile's PATH (uv in ~/.local/bin), which a plain `ssh host COMMAND` leaves out
    ssh -o BatchMode=yes -o ConnectTimeout=10 "$KEI_REMOTE" "bash -lc $(printf %q "cd $KEI_REMOTE_DIR && $1")"
  fi
}

# rpath PATH: PATH in the remote repository as rsync's source or destination
rpath() {
  if [ "$KEI_REMOTE" = local ]; then echo "$KEI_REMOTE_DIR/$1"; else echo "$KEI_REMOTE:$KEI_REMOTE_DIR/$1"; fi
}

sha256() { if command -v sha256sum >/dev/null; then sha256sum "$@"; else shasum -a 256 "$@"; fi; }
sha256_check() { if command -v sha256sum >/dev/null; then sha256sum -c "$@"; else shasum -a 256 -c "$@"; fi; }

# same_code: both machines on the same commit, without changes to tracked files (else return 1)
same_code() {
  local here there
  here=$(git rev-parse HEAD) || return 1
  there=$(rsh 'git rev-parse HEAD') || { twopc_log "cannot reach the remote ($KEI_REMOTE)"; return 1; }
  [ "$here" = "$there" ] || { twopc_log "different commits: here $here, remote $there (git pull on both)"; return 1; }
  git diff --quiet HEAD -- . || { twopc_log "local changes to tracked files"; return 1; }
  rsh 'git diff --quiet HEAD -- .' || { twopc_log "remote changes to tracked files"; return 1; }
}

# push_set data/NAME: send a finished data set (its .done) to the remote; .done goes last, so the remote sees a set
# as finished only when all of it is there. Never deletes anything on the remote.
push_set() {
  local d=${1%/}
  [ -f "$d/.done" ] || { twopc_log "$d is not finished (no $d/.done)"; return 1; }
  [ "$KEI_REMOTE" = local ] && mkdir -p "$KEI_REMOTE_DIR/$d"
  rsync -a --partial --exclude .done "$d/" "$(rpath "$d/")" && rsync -a "$d/.done" "$(rpath "$d/.done")"
}

# remote_done PATH: the file exists on the remote
remote_done() { rsh "test -f $1"; }

# pull_run runs/NAME: fetch a finished training run (its DONE: sha256sum of last.pt, written after train.py
# exited 0) and check last.pt against it. Return 2 if the run is not finished yet.
pull_run() {
  local d=${1%/}
  remote_done "$d/DONE" || { twopc_log "$d is not finished on the remote (no $d/DONE)"; return 2; }
  mkdir -p "$d"
  rsync -a --partial "$(rpath "$d/")" "$d/" && sha256_check "$d/DONE"
}

# mark_run runs/NAME: write DONE (on the machine that trained)
mark_run() { sha256 "${1%/}/last.pt" > "${1%/}/DONE.tmp" && mv "${1%/}/DONE.tmp" "${1%/}/DONE"; }

# remote_bg NAME 'COMMAND': start COMMAND in the remote repository, detached from this ssh session (it goes on if
# the Mac sleeps or the cable is pulled). Output: logs/twopc/NAME.log, exit status: logs/twopc/NAME.status.
# Does nothing if NAME is still running there.
remote_bg() {
  local n=$1 c=$2
  rsh "mkdir -p logs/twopc; p=\$(cat logs/twopc/$n.pid 2>/dev/null); \
       if [ -n \"\$p\" ] && kill -0 \"\$p\" 2>/dev/null; then echo \"$n is running (pid \$p)\"; exit 0; fi; \
       rm -f logs/twopc/$n.status; \
       nohup setsid bash -c '$c; echo \$? > logs/twopc/$n.status' >> logs/twopc/$n.log 2>&1 < /dev/null & \
       echo \$! > logs/twopc/$n.pid; echo \"started $n (pid \$!)\""
}

# remote_wait NAME: wait for remote_bg's NAME to end; return its exit status
remote_wait() {
  local n=$1 s
  while :; do
    s=$(rsh "cat logs/twopc/$n.status 2>/dev/null") && [ -n "$s" ] && { twopc_log "$n ended ($s)"; return "$s"; }
    rsh "p=\$(cat logs/twopc/$n.pid 2>/dev/null); [ -n \"\$p\" ] && kill -0 \"\$p\" 2>/dev/null" || {
      s=$(rsh "cat logs/twopc/$n.status 2>/dev/null")
      [ -n "$s" ] && return "$s"
      twopc_log "$n is not running on the remote and left no status"; return 1; }
    sleep "$KEI_POLL"
  done
}

# wait_remote_file PATH [JOB]: poll until PATH exists on the remote; with JOB, give up when that remote_bg job has
# ended without it
wait_remote_file() {
  local f=$1 j=${2:-} s
  until remote_done "$f"; do
    if [ -n "$j" ]; then
      s=$(rsh "cat logs/twopc/$j.status 2>/dev/null")
      [ -n "$s" ] && ! remote_done "$f" && { twopc_log "$j ended ($s) without $f"; return 1; }
    fi
    sleep "$KEI_POLL"
  done
}

# stage NAME COMMAND...: run COMMAND (a function or a program) and append its wall time to $KEI_TIMES:
# round, machine, stage, start, end (epoch seconds), seconds, exit status. Returns COMMAND's status.
stage() {
  local n=$1 t0 t1 rc
  shift
  mkdir -p "$(dirname "$KEI_TIMES")"
  t0=$(date +%s)
  twopc_log "stage $n: start"
  "$@"
  rc=$?
  t1=$(date +%s)
  printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\n' "$KEI_ROUND" "$(hostname -s)" "$n" "$t0" "$t1" $((t1 - t0)) "$rc" \
      >> "$KEI_TIMES"
  twopc_log "stage $n: end ($((t1 - t0)) s, status $rc)"
  return $rc
}
