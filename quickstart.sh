#!/usr/bin/env bash
# Prepare Phosphor in the current Linux user's session and run it as a user service.
set -euo pipefail
umask 077
here=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
root="${XDG_DATA_HOME:-$HOME/.local/share}/phosphor-harness"
inspect=no
prepare=no
manual=no
upgrade=no
install_request=("$@")
camera=(--camera)
usage() {
    cat <<'USAGE'
Usage: phosphor [--doctor | --prepare-only] [--manual OPTIONS]
       phosphor {status|logs|stop|skills|tray|observatory|update|model [phosphor|prism]}
       phosphor resources [auto|manual [--reserve-mib N] [--cpu-threads N] [--cache-mib N] [--microbatch N]]
       phosphor benchmark [--iterations N] [--max-tokens N]
       phosphor prism-backend [--python PATH] --profile FILE --cuda-memory-limit-mib N [--performance-profile PROFILE] [native server options]

Without options, install dependencies and the verified model, select the default
microphone and speaker, and start the Phosphor user service.

--doctor        Show detected hardware and audio devices without installing.
--prepare-only  Prepare the runtime and download weights without starting it.
--manual        Allow explicit overrides.
  --root DIR --microphone NAME --speaker NAME --channels COUNT --channel INDEX
  --gpu UUID --python PATH --voice-python PATH --talker-python PATH
  --tools-python PATH --llama-server PATH --weights DIR --profile FILE
  --camera-device /dev/videoN (repeatable) --no-camera --context auto|TOKENS
  --performance-profile balanced|auto|accelerated
USAGE
}
fail() { printf 'Phosphor: %s\n' "$*" >&2; exit 1; }
need() { command -v "$1" >/dev/null 2>&1; }

case "${1:-}" in
    resources)
        shift
        [[ -r "$root/current/sophon_harness/resource_limits.py" ]] || fail "install Phosphor to manage resources"
        exec /usr/bin/python3 "$root/current/sophon_harness/resource_limits.py" --root "$root" "$@" ;;
    prism-backend)
        shift
        [[ -r "$root/service.env" ]] || fail "install Phosphor before starting a managed Prism backend"
        source "$root/service.env"
        [[ -r "$code/scripts/run_prism_backend.py" ]] || fail "upgrade Phosphor before starting a managed Prism backend"
        native_python=$voice_python
        if [[ "${1:-}" == --python ]]; then
            (( $# >= 2 )) || fail "--python requires a path"
            native_python=$2; shift 2
        fi
        # The server requires its own native model environment and the original
        # authenticated acoustic profile. Do not select a device or bypass the broker.
        export PYTHONPATH="$sources/fine_tuning_suite:$code${PYTHONPATH:+:$PYTHONPATH}"
        export PHOSPHOR_PERSONALITY_ROOT="$root"
        exec "$native_python" "$code/scripts/run_prism_backend.py" --speech-language-guidance --performance-profile "${performance_profile:-balanced}" "$@" ;;
    benchmark)
        shift
        [[ -r "$root/current/scripts/benchmark_backplane.py" ]] || fail "install Phosphor to benchmark its local backplane"
        exec /usr/bin/python3 "$root/current/scripts/benchmark_backplane.py" "$@" ;;
    model)
        [[ $# -le 2 ]] || fail "use phosphor model [phosphor|prism]"
        control="$root/current/sophon_harness/control.py"
        [[ -r "$control" ]] || fail "install Phosphor to manage its models"
        if [[ $# -eq 1 ]]; then exec /usr/bin/python3 "$control" selected "$root"; fi
        exec /usr/bin/python3 "$control" select "$root" "$2" ;;
    status|stop|logs|skills|tray|observatory|update)
        [[ $# -eq 1 ]] || fail "use phosphor $1 without extra options"
        case "$1" in
            status) exec systemctl --user status phosphor.service ;;
            stop) exec systemctl --user disable --now phosphor.service ;;
            logs) exec journalctl --user-unit phosphor.service -f ;;
            tray)
                [[ -r "$root/current/sophon_harness/tray.py" ]] || fail "install Phosphor to use the tray"
                exec /usr/bin/python3 "$root/current/sophon_harness/control.py" ensure-tray "$root" ;;
            observatory)
                [[ -r "$root/current/sophon_harness/runtime_observatory_window.py" ]] || fail "install Phosphor to use the observatory"
                exec /usr/bin/python3 "$root/current/sophon_harness/runtime_observatory_window.py" "$root" ;;
            update) exec systemctl --user start phosphor-update.service ;;
            skills)
                [[ -r "$root/service.env" ]] || fail "run phosphor to start the service and initialize local state"
                source "$root/service.env"
                PYTHONPATH="$code${PYTHONPATH:+:$PYTHONPATH}" exec "$tools_python" -m sophon_harness.cli \
                    --token-file "$state/portal.token" skills ;;
        esac ;;
esac

python=python3
voice_python='' talker_python='' tools_python='' llama='' weights='' profile=''
microphone='' speaker='' channels='' channel=0 gpu='' context=auto performance_profile=''
performance_profile_explicit=no
overrides=no
while (($#)); do
    case "$1" in
        -h|--help) usage; exit 0 ;;
        --doctor) inspect=yes ;;
        --prepare-only) prepare=yes ;;
        --update-install) upgrade=yes ;;
        --manual) manual=yes ;;
        --no-camera) overrides=yes; camera=() ;;
        --root|--microphone|--speaker|--channels|--channel|--gpu|--python|--voice-python|--talker-python|--tools-python|--llama-server|--weights|--profile|--camera-device|--context|--performance-profile)
            (($# >= 2)) && [[ -n "$2" && "$2" != --* ]] || fail "$1 requires a value"
            overrides=yes
            case "$1" in
                --root) root=$2 ;; --microphone) microphone=$2 ;; --speaker) speaker=$2 ;;
                --channels) channels=$2 ;; --channel) channel=$2 ;; --gpu) gpu=$2 ;;
                --python) python=$2 ;; --voice-python) voice_python=$2 ;;
                --talker-python) talker_python=$2 ;; --tools-python) tools_python=$2 ;;
                --llama-server) llama=$2 ;; --weights) weights=$2 ;; --profile) profile=$2 ;;
                --camera-device) [[ ${#camera[@]} -gt 0 ]] || camera=(--camera); camera+=(--camera-device "$2") ;;
                --context) context=$2 ;;
                --performance-profile) performance_profile=$2; performance_profile_explicit=yes ;;
            esac
            shift ;;
        *) fail "unknown option $1. Run phosphor --help." ;;
    esac
    shift
done
[[ "$overrides" == no || "$manual" == yes ]] || fail "explicit overrides require --manual"
[[ $(uname -s) == Linux ]] || fail "Linux is required"
case $(uname -m) in x86_64|aarch64) ;; *) fail "unsupported CPU architecture $(uname -m)" ;; esac
[[ $EUID -ne 0 ]] || [[ "$inspect" == yes ]] || fail "run as the desktop user so Phosphor can use its audio session"
ram_mib=$(awk '/^MemTotal:/ {print int($2 / 1024)}' /proc/meminfo)
jetson_args=() l4t='' jetson_torch_source='' jetson_sm='' jetson_driver=''
if [[ -r /etc/nv_tegra_release ]] || grep -aqs tegra /proc/device-tree/compatible ||
        grep -aqs Jetson /proc/device-tree/model || [[ $(uname -r) == *tegra* ]]; then
    [[ $(uname -m) == aarch64 ]] || fail "the Jetson runtime requires ARM64 Linux"
    jetson_args=(--unified-memory)
    if [[ -r /etc/nv_tegra_release ]]; then
        l4t=$(sed -nE 's/^# R([0-9]+).*REVISION: ([0-9]+(\.[0-9]+)?).*/\1.\2/p' /etc/nv_tegra_release)
    fi
    if [[ -z "$l4t" ]] && need dpkg-query; then
        l4t=$(dpkg-query -W -f='${Version}' nvidia-l4t-core 2>/dev/null | sed -nE 's/^([0-9]+\.[0-9]+(\.[0-9]+)?).*/\1/p')
    fi
    l4t=${l4t:-unknown}
    if jetson_probe=$(timeout --kill-after=3 12 /usr/bin/python3 "$here/scripts/jetson_runtime.py" --l4t "$l4t" 2>&1); then
        read -r jetson_gpu jetson_sm jetson_driver jetson_torch_source _ <<< "$jetson_probe"
    elif [[ "$inspect" == yes ]]; then
        printf '%s\n' "$jetson_probe" >&2
    else
        fail "${jetson_probe:-the Jetson CUDA driver probe timed out}"
    fi
fi
gpu_rows=""
if [[ ${#jetson_args[@]} -eq 0 ]] && need nvidia-smi; then
    gpu_rows=$(nvidia-smi --query-gpu=uuid,memory.total,compute_cap --format=csv,noheader,nounits 2>/dev/null || :)
fi
printf 'Linux %s · %s CPU threads · %s MiB RAM\n' "$(uname -m)" "$(nproc)" "$ram_mib"
if (( ${#jetson_args[@]} )); then
    printf 'Jetson L4T %s · unified memory' "$l4t"
    if [[ -n "$jetson_sm" ]]; then printf ' · CUDA driver API %s · compute capability %s' "$jetson_driver" "$jetson_sm"; fi
    printf '\n'
fi
if [[ -n "$gpu_rows" ]]; then printf '%s\n' "$gpu_rows"; fi
if [[ "$inspect" == yes ]]; then
    if [[ -n "$jetson_torch_source" ]]; then printf 'Jetson runtime candidate: %s\n' "$jetson_torch_source"; fi
    if need pactl; then
        printf 'Microphone: '; pactl get-default-source || :
        printf 'Speaker: '; pactl get-default-sink || :
    else
        printf 'PulseAudio utilities are not installed.\n'
    fi
    exit 0
fi
if [[ "$context" != auto ]]; then
    [[ "$context" =~ ^[1-9][0-9]{3,6}$ ]] && ((context <= 1048576)) ||
        fail "provide auto or a context size from 1000 to 1048576 tokens"
fi
if [[ ${#jetson_args[@]} -gt 0 ]]; then
    gpu=${gpu:-$jetson_gpu}
    [[ "$gpu" == "$jetson_gpu" ]] || fail "select integrated Jetson CUDA device $jetson_gpu"
    export OMNI_CUDA_ARCHITECTURES=${jetson_sm/./}
else
    selected=$(awk -F ', *' -v wanted="$gpu" '$1 ~ /^GPU-/ && $2 >= 15360 && $3 >= 8 && (wanted == "" || $1 == wanted) {print $1, $3; exit}' <<< "$gpu_rows")
    [[ -n "$selected" ]] || fail "one NVIDIA Ampere or newer GPU with at least 16 GB is required"
    read -r gpu capability <<< "$selected"
    export OMNI_CUDA_ARCHITECTURES=${capability/./}
fi

if [[ -z "$performance_profile" ]]; then
    if [[ -r "$root/service.env" ]]; then
        read -r saved_profile saved_explicit < <(bash -c 'source "$1"; printf "%s %s\n" "${performance_profile:-balanced}" "${performance_profile_explicit:-no}"' bash "$root/service.env")
        if [[ "$saved_explicit" == yes || "$saved_profile" == accelerated || "$saved_profile" == auto ]]; then
            performance_profile=$saved_profile
            performance_profile_explicit=$saved_explicit
        fi
    fi
    if [[ -z "$performance_profile" ]]; then
        performance_profile=balanced
        if (( ${#jetson_args[@]} == 0 )); then
            capacity_mib=$(awk -F ', *' -v wanted="$gpu" '$1 == wanted {print int($2); exit}' <<< "$gpu_rows")
            if [[ "$capacity_mib" =~ ^[0-9]+$ ]] && ((capacity_mib < 36864)); then
                performance_profile=auto
            fi
        fi
    fi
fi
case "$performance_profile" in balanced|auto|accelerated) ;; *) fail "invalid performance profile: $performance_profile" ;; esac

use_broker=no
if need docker; then
    if broker_status=$(docker gpu discover 2>&1); then
        printf '%s\n' "$broker_status"
        [[ "$gpu" == GPU-* ]] || fail "the GPU broker requires a physical GPU UUID"
        use_broker=yes
    elif [[ -d /usr/local/share/ollama-unify || ( "$broker_status" != *'unknown command: docker gpu'* &&
            "$broker_status" != *"'gpu' is not a docker command"* ) ]]; then
        fail "GPU broker discovery failed: $broker_status"
    fi
elif [[ -d /usr/local/share/ollama-unify ]]; then
    fail "this host requires docker gpu and its broker"
fi

packages=()
if [[ "$prepare" == no ]] && [[ -f "$root/preferences.json" ]] &&
    /usr/bin/python3 -c 'import json,sys; sys.exit(json.load(open(sys.argv[1])).get("direct_usb_playback") is not True)' "$root/preferences.json"; then
    need arecord || packages+=(alsa-utils)
    /usr/bin/python3 -c 'import ctypes; ctypes.CDLL("libspeexdsp.so.1")' 2>/dev/null || packages+=(libspeexdsp1)
fi
for requirement in git:git curl:curl cmake:cmake g++:build-essential pkg-config:pkg-config \
    ffmpeg:ffmpeg pactl:pulseaudio-utils v4l2-ctl:v4l-utils tmux:tmux flock:util-linux; do
    need "${requirement%%:*}" || packages+=("${requirement#*:}")
done
# Install requirements of the environment's own packages that nothing visible provides.
# Packages present only in ~/.local do not count, and system packages are not completed.
complete_requirements() {
    local env_python=$1 here_dir=$2 missing pass
    for pass in 1 2 3 4; do
        mapfile -t missing < <("$env_python" "$here_dir/scripts/missing_requirements.py" | sed '/^$/d')
        (( ${#missing[@]} )) || return 0
        "$env_python" -m pip install "${missing[@]}"
    done
    fail "could not complete the voice environment's requirements: ${missing[*]}"
}
check_python() { "$1" -c 'import sys, venv, ensurepip; assert (3,10) <= sys.version_info[:2] <= (3,12)'; }
if ! check_python "$python" 2>/dev/null; then
    if [[ "$python" == python3 ]]; then
        for candidate in python3.12 python3.11 python3.10; do
            if check_python "$candidate" 2>/dev/null; then python=$candidate; break; fi
        done
    fi
fi
if ! check_python "$python" 2>/dev/null; then
    [[ "$python" == python3 ]] || fail "provide Python 3.10–3.12 with venv"
    packages+=(python3 python3-venv)
fi
if ! pkg-config --exists libssl 2>/dev/null; then packages+=(libssl-dev); fi
if [[ "$prepare" == no ]] && ! /usr/bin/python3 -c \
    'import gi; gi.require_version("Gtk", "3.0"); gi.require_version("AyatanaAppIndicator3", "0.1")' 2>/dev/null; then
    packages+=(python3-gi python3-gi-cairo gir1.2-gtk-3.0 gir1.2-ayatanaappindicator3-0.1)
fi
# Install common desktop helpers during initial setup.
if [[ "$prepare" == no && "$upgrade" != yes ]]; then
    for requirement in xdotool:xdotool wmctrl:wmctrl xwininfo:x11-utils xrandr:x11-xserver-utils scrot:scrot tesseract:tesseract-ocr; do
        need "${requirement%%:*}" || packages+=("${requirement#*:}")
    done
    if ! /usr/bin/python3 -c 'import gi; gi.require_version("Atspi", "2.0")' 2>/dev/null; then
        packages+=(gir1.2-atspi-2.0)
    fi
fi
desktop=${XDG_CURRENT_DESKTOP:-${XDG_SESSION_DESKTOP:-}}
if [[ "$prepare" == no && ( -n "${WAYLAND_DISPLAY:-}" || "${XDG_SESSION_TYPE:-}" == wayland ) &&
      ":${desktop,,}:" == *:gnome* ]] &&
    ! /usr/bin/python3 -c 'import gi; gi.require_version("Gst", "1.0"); from gi.repository import Gst; Gst.init(None); assert all(Gst.ElementFactory.find(name) for name in ("pipewiresrc", "videoconvert", "pngenc", "appsink"))' 2>/dev/null; then
    packages+=(gir1.2-gstreamer-1.0 gstreamer1.0-pipewire gstreamer1.0-plugins-base gstreamer1.0-plugins-good)
fi
if (( ${#packages[@]} )); then
    need apt-get && need sudo || fail "install missing system packages: ${packages[*]}"
    sudo_options=()
    if [[ "$upgrade" == yes ]]; then sudo_options=(-n); fi
    sudo "${sudo_options[@]}" apt-get update
    sudo "${sudo_options[@]}" apt-get install -y "${packages[@]}"
fi
check_python "$python" || fail "Python 3.10–3.12 with venv is required"
if (( ${#jetson_args[@]} )); then
    jetson_probe=$(timeout --kill-after=3 12 "$python" "$here/scripts/jetson_runtime.py" --l4t "$l4t") ||
        fail "could not probe Jetson CUDA from $python"
    read -r _ _ _ jetson_torch_source torch_wheel <<< "$jetson_probe"
    python_tag=$("$python" -c 'import sys; print(f"cp{sys.version_info[0]}{sys.version_info[1]}")')
    printf 'Jetson Python ABI %s · PyTorch source %s\n' "$python_tag" "$jetson_torch_source"
    if [[ "$jetson_torch_source" == system && -z "$voice_python" ]]; then
        managed_jetson=$root/voice-system-$python_tag-${jetson_driver:0:2}-$jetson_sm/bin/python
        if ! CUDA_VISIBLE_DEVICES="$gpu" timeout --kill-after=5 120 "$python" "$here/scripts/jetson_runtime.py" --verify-torch "$jetson_sm" 2>/dev/null &&
                ! CUDA_VISIBLE_DEVICES="$gpu" timeout --kill-after=5 120 "$managed_jetson" "$here/scripts/jetson_runtime.py" --verify-torch "$jetson_sm" 2>/dev/null; then
            fail "provide CUDA PyTorch for L4T $l4t, driver $jetson_driver and $python_tag, or use --manual --voice-python with a working environment"
        fi
    fi
fi

if [[ "$prepare" == no ]]; then
    systemctl --user list-units --no-legend >/dev/null || fail "log in to a Linux session with a systemd user manager"
    detected_route=$(PYTHONPATH="$here" "$python" -c '
import sys
from sophon_harness.alsa_duplex import installed_route
from sophon_harness.pulse_audio import AudioRouteChanged, select_devices
try:
    source, sink, root, upgrade = sys.argv[1:]
    reserved = installed_route(root, source, sink) if upgrade == "yes" else None
    print(*(reserved or select_devices(source or None, sink or None, prefer_default=True)), sep="\n")
except AudioRouteChanged as error:
    sys.exit(str(error))
' "$microphone" "$speaker" "$root" "$upgrade") ||
        fail "choose a microphone and speaker in system audio settings, or specify them with --manual"
    mapfile -t route <<< "$detected_route"
    detected_microphone=${route[0]}
    detected_speaker=${route[1]:-}
    channels=${channels:-${route[2]:-}}
    [[ -n "$detected_microphone" && "$detected_microphone" != *.monitor && -n "$detected_speaker" ]] ||
        fail "choose a microphone and speaker in system audio settings, or specify them with --manual"
    if [[ -z "$channels" ]]; then
        channels=$(pactl -f json list sources | "$python" -c '
import json, sys
for source in json.load(sys.stdin):
    if source["name"] == sys.argv[1]:
        print(len(source["channel_map"].split(",")))
        break
' "$detected_microphone")
    fi
    [[ "$channels" =~ ^[1-9][0-9]?$ && "$channel" =~ ^(0|[1-9][0-9]?)$ ]] &&
        (( channels <= 32 && channel < channels )) || fail "could not determine an input channel for $microphone"
    printf 'Detected microphone %s, channel %s of %s, and speaker %s\n' \
        "$detected_microphone" "$channel" "$channels" "$detected_speaker"
fi

mkdir -p "$root"
root=$(realpath "$root")
exec 9>"$root/setup.lock"
flock -n 9 || fail "another setup is already running for $root"
if [[ "$upgrade" == yes && ! -f "$root/service.env" ]]; then
    fail "install Phosphor before applying an update"
fi
state=$root/state
# Installs and services use only their own environments. On Jetson the voice venv sees
# JetPack's system packages, but never packages from ~/.local, which pip would otherwise
# count as already installed and leave out of the venv.
export PYTHONNOUSERSITE=1
runtime_version=$("$python" -c 'import json,sys; print(json.load(open(sys.argv[1]))["version"])' "$here/package.json")
code=$root/releases/$runtime_version
mkdir -p "$code/sophon_harness" "$code/scripts" "$state"
cp "$here"/sophon_harness/*.py "$here/sophon_harness/observatory-icon.png" "$code/sophon_harness/"
mkdir -p "$code/sophon_harness/voice_presets"
cp "$here"/sophon_harness/voice_presets/*.safetensors "$code/sophon_harness/voice_presets/"
cp "$here/scripts/supervise_service.sh" "$here/scripts/run_service.sh" "$here/scripts/context_size.py" "$here/scripts/performance_profile.py" "$here/scripts/benchmark_backplane.py" "$here/scripts/run_prism_backend.py" "$here/scripts/prism_acoustic_reference.py" \
    "$here/scripts/fetch_phosphor.py" "$here/scripts/jetson_runtime.py" "$here/scripts/prepare_neural_commits.py" \
    "$here/scripts/neural_commit_worker.py" "$here/scripts/phosphor-weights.sha256" "$code/scripts/"
cp "$here/ornith-profile.example.json" "$code/"
profile=$(realpath "${profile:-$code/ornith-profile.example.json}")
[[ -f "$profile" ]] || fail "profile file is missing"
sources=$("$python" "$here/scripts/fetch_sources.py" "$root/sources" --runtime-root)

if [[ -z "$tools_python" ]]; then
    [[ -x "$root/tools/bin/python" ]] || "$python" -m venv "$root/tools"
    tools_python=$root/tools/bin/python
    if [[ ! -f "$root/tools/.ready-$runtime_version" ]]; then
        "$tools_python" -m pip install "huggingface-hub==0.36.0" "$sources/qwen_omni_adapters[pdf]"
        touch "$root/tools/.ready-$runtime_version"
    fi
fi
tools_python=$(command -v "$tools_python") || fail "tool Python is missing"

jetson_torch_ok() {
    local env_python=$1
    shift
    CUDA_VISIBLE_DEVICES="$gpu" timeout --kill-after=5 120 "$env_python" "$here/scripts/jetson_runtime.py" --verify-torch "$jetson_sm" "$@"
}

voice_probe_args=()
if [[ -z "$talker_python" ]]; then voice_probe_args=(--require-audio); fi
voice_ready=
if [[ -z "$voice_python" ]]; then
    voice_env=$root/voice
    case "$jetson_torch_source" in
        cu132) voice_env=$root/voice-cu132-$python_tag-$jetson_sm ;;
        cu130) [[ "$python_tag" == cp312 ]] && voice_env=$root/voice-cu130 || voice_env=$root/voice-cu130-$python_tag ;;
        cu126) voice_env=$root/voice-cu126-$python_tag ;;
        system) voice_env=$root/voice-system-$python_tag-${jetson_driver:0:2}-$jetson_sm ;;
    esac
    voice_python=$voice_env/bin/python
    # Repair a voice environment whose JetPack PyTorch was replaced, even if it was marked ready.
    if (( ${#jetson_args[@]} )) && [[ -x "$voice_python" ]] &&
            ! jetson_torch_ok "$voice_python" "${voice_probe_args[@]}" 2>/dev/null; then
        rm -f "$voice_env"/.ready-*
    fi
    if [[ ! -x "$voice_python" ]]; then
        if (( ${#jetson_args[@]} )); then
            "$python" -m venv --system-site-packages "$voice_env"
        else
            "$python" -m venv "$voice_env"
        fi
    fi
    if [[ ! -f "$voice_env/.ready-$runtime_version" ]]; then
        torch_packages=()
        if (( ${#jetson_args[@]} == 0 )); then
            torch_version=2.7.1
            # The 2.7.1 CUDA indexes lack matching ARM64 TorchAudio wheels.
            if [[ $(uname -m) == aarch64 ]]; then torch_version=2.11.0; fi
            torch_build=cu126
            if (( ${capability%%.*} >= 10 )); then torch_build=cu128; fi
            torch_packages=("torch==$torch_version+$torch_build")
            if [[ -z "$talker_python" ]]; then
                torch_packages+=("torchaudio==$torch_version+$torch_build")
            fi
            "$voice_python" -m pip install --index-url "https://download.pytorch.org/whl/$torch_build" "${torch_packages[@]}"
        fi

        if (( ${#jetson_args[@]} )); then
            if [[ "$jetson_torch_source" == cu132 ]]; then
                if ! jetson_torch_ok "$voice_python" 2>/dev/null ||
                        ! "$voice_python" -c 'import torch, sys; assert str(torch.__version__) == sys.argv[1]' "$torch_wheel" 2>/dev/null; then
                    "$voice_python" -m pip install --index-url https://download.pytorch.org/whl/cu132 "torch==$torch_wheel"
                fi
                jetson_torch_ok "$voice_python" ||
                    fail "the CUDA 13.2 PyTorch build cannot execute on this Orin GPU"
                if [[ -z "$talker_python" ]] && ! jetson_torch_ok "$voice_python" --require-audio 2>/dev/null; then
                    "$voice_python" -m pip install --index-url https://download.pytorch.org/whl/cu132 \
                        "torch==$torch_wheel" "torchaudio==2.11.1+cu132"
                fi
            elif [[ "$jetson_torch_source" == cu126 || "$jetson_torch_source" == cu130 ]]; then
                if ! jetson_torch_ok "$voice_python" "${voice_probe_args[@]}" 2>/dev/null; then
                    "$voice_python" -m pip install --force-reinstall \
                        --index-url "https://download.pytorch.org/whl/$jetson_torch_source" \
                        "torch==2.11.0+$jetson_torch_source" "torchaudio==2.11.0+$jetson_torch_source"
                fi
            elif ! jetson_torch_ok "$voice_python" 2>/dev/null; then
                [[ "$jetson_torch_source" != system ]] || fail \
                    "install working CUDA PyTorch for L4T $l4t, driver $jetson_driver and $python_tag, or give --manual --voice-python"
                # Remove incompatible PyPI CUDA packages only from a managed JetPack 6 venv.
                mapfile -t pypi_cuda < <("$voice_python" - <<'PY'
import sys
from importlib import metadata
from pathlib import Path
for dist in metadata.distributions():
    name = (dist.metadata["Name"] or "").lower()
    try:
        owned = Path(dist.locate_file("")).resolve().is_relative_to(Path(sys.prefix).resolve())
    except (OSError, ValueError):
        owned = False
    if owned and (name == "triton" or name.startswith("nvidia-")):
        print(name)
PY
)
                if (( ${#pypi_cuda[@]} )); then "$voice_python" -m pip uninstall -y "${pypi_cuda[@]}"; fi
                "$voice_python" -m pip install --force-reinstall --no-deps \
                    "https://developer.download.nvidia.com/compute/redist/jp/$jetson_torch_source/pytorch/$torch_wheel"
            fi
            jetson_pins=$voice_env/jetson-constraints.txt
            "$voice_python" -c 'from importlib.metadata import version; print("torch==" + version("torch")); print("numpy==1.26.1")' > "$jetson_pins"
            export PIP_CONSTRAINT=$jetson_pins
            "$voice_python" -m pip install filelock typing-extensions sympy networkx jinja2 fsspec
            "$voice_python" -m pip install -r "$here/requirements-orin-voice.txt" \
                'aiohttp==3.12.15' 'librosa==0.11.0' 'einops==0.8.1'
            # torch-einops-utils declares torch>=2.5 but runs on the JetPack 2.4 build.
            "$voice_python" -m pip install --no-deps 'x-transformers==2.31.7' 'torch-einops-utils==0.2.10'
            "$voice_python" -m pip install einx loguru packaging
            if [[ -z "$talker_python" && "$jetson_torch_source" != cu126 && "$jetson_torch_source" != cu130 ]] &&
                    [[ "$jetson_torch_source" != cu132 ]] &&
                    ! jetson_torch_ok "$voice_python" --require-audio 2>/dev/null; then
                torch_version=$("$voice_python" -c 'import re,torch; print(re.match(r"\d+\.\d+\.\d+",torch.__version__)[0])')
                "$voice_python" -m pip install 'wheel==0.45.1' 'ninja==1.11.1.4'
                USE_CUDA=0 USE_FFMPEG=0 USE_SOX=0 BUILD_SOX=0 MAX_JOBS=2 \
                    "$voice_python" -m pip install --no-build-isolation --no-deps "git+https://github.com/pytorch/audio.git@v$torch_version"
            fi
            jetson_torch_ok "$voice_python" "${voice_probe_args[@]}" ||
                fail "the managed voice environment failed the Jetson CUDA and audio runtime checks"
        else
            # Keep these exact wheels while resolving dependencies that also require torch.
            "$voice_python" -m pip install -r "$here/requirements-orin-voice.txt" \
                'aiohttp==3.12.15' 'librosa==0.11.0' 'x-transformers==2.31.7' 'einops==0.8.1' "${torch_packages[@]}"
        fi
        complete_requirements "$voice_python" "$here"
        unset PIP_CONSTRAINT
        voice_ready=$voice_env/.ready-$runtime_version
    fi
fi
voice_python=$(command -v "$voice_python") || fail "voice Python is missing"
talker_python=$(command -v "${talker_python:-$voice_python}") || fail "Talker Python is missing"
"$voice_python" -c 'import torch, onnxruntime, soundfile, scipy; assert torch.version.cuda' ||
    fail "the voice Python needs CUDA PyTorch and the pinned audio dependencies"
"$talker_python" -c 'import torch, torchaudio, aiohttp, librosa, x_transformers, einops, transformers; assert torch.version.cuda' ||
    fail "the Talker Python needs CUDA PyTorch and matching torchaudio"
if (( ${#jetson_args[@]} )); then
    jetson_torch_ok "$voice_python" || fail "the voice Python needs working Jetson CUDA PyTorch"
    jetson_torch_ok "$talker_python" --require-audio || fail "the Talker Python needs working Jetson CUDA PyTorch and TorchAudio"
fi
if [[ -n "$voice_ready" ]]; then touch "$voice_ready"; fi

# Independent CPU recognition supplies evidence when the native audio bridge
# and a second recognizer disagree. The native model remains usable on hosts
# where a compatible CPU wheel or the reference download is unavailable.
if "$voice_python" -c 'import faster_whisper' 2>/dev/null || "$voice_python" -m pip install 'faster-whisper>=1.1,<2'; then
    if ! PYTHONPATH="$here" "$voice_python" -c 'from scripts.prism_acoustic_reference import prepare_reference_model; prepare_reference_model()'; then
        echo "Phosphor CPU recognition reference unavailable; native recognition remains enabled." >&2
    fi
else
    echo "Phosphor CPU recognition reference is unsupported on this environment; using native recognition." >&2
fi

# Locally enrolled face/voice recognition and cross-modal scene recall run
# on CPU. These pinned assets are optional when the host cannot provide the
# required runtime; the ordinary voice and tools service remains usable.
if ! "$voice_python" -c 'import cv2; assert hasattr(cv2, "FaceDetectorYN") and hasattr(cv2, "FaceRecognizerSF")' 2>/dev/null && \
        ! "$voice_python" -m pip install 'opencv-python-headless==4.10.0.84'; then
    echo "Face recognition runtime unavailable; ordinary voice and camera tools remain enabled." >&2
fi
if ! PYTHONPATH="$here" "$voice_python" -m sophon_harness.perception_memory "$root/perception-models"; then
    echo "Some Phosphor perception assets are unavailable; available modalities remain usable." >&2
fi

if [[ -n "$weights" && "$(realpath -m "$weights")" != "$(realpath -m "$root/weights")" ]]; then
    weights=$(realpath "$weights")
    "$tools_python" "$here/scripts/fetch_phosphor.py" "$weights" --verify-only
else
    weights=$root/weights
    "$tools_python" "$here/scripts/fetch_phosphor.py" "$weights"
fi

if [[ -z "$llama" ]]; then
    vendor_dir=$sources/llama_cpp
    build_dir=$vendor_dir/build
    if [[ -r "$root/service.env" ]]; then
        # A change to an unrelated source pin need not rebuild an identical
        # llama.cpp checkout. Reuse the previously installed verified binary.
        previous_llama=$(bash -c 'source "$1"; printf "%s" "$llama"' bash "$root/service.env")
        previous_build=${previous_llama%/bin/llama-server}
        previous_vendor=${previous_build%/*}
        if [[ "$previous_vendor" == "$root"/sources*/llama_cpp && "$previous_vendor" != "$vendor_dir" && "$previous_llama" == "$previous_vendor"/build*/bin/llama-server && -x "$previous_llama" ]] &&
                [[ "$(git -C "$previous_vendor" rev-parse HEAD 2>/dev/null)" == "$(git -C "$vendor_dir" rev-parse HEAD)" ]] &&
                git -C "$previous_vendor" apply --reverse --check "$here/scripts/llama-headless-ui.patch" 2>/dev/null; then
            reuse_build=yes
            if (( ${#jetson_args[@]} )); then
                previous_projector_sum=$(sha256sum "$here/scripts/llama-cpu-projector-mmap.patch")
                if [[ ! -f "$previous_build/.phosphor-projector-${previous_projector_sum%% *}" ]] ||
                        ! CUDA_VISIBLE_DEVICES="$gpu" timeout --kill-after=3 15 "$previous_llama" --list-devices 2>&1 | grep '^  *CUDA0:' >/dev/null; then
                    reuse_build=no
                fi
            fi
            if [[ "$reuse_build" == yes ]]; then
                vendor_dir=$previous_vendor
                build_dir=$previous_build
                printf 'Reusing verified llama.cpp build from %s\n' "$build_dir"
            fi
        fi
    fi
    if (( ${#jetson_args[@]} )) && [[ -x "$build_dir/bin/llama-server" ]] &&
            ! CUDA_VISIBLE_DEVICES="$gpu" timeout --kill-after=3 15 "$build_dir/bin/llama-server" --list-devices 2>&1 | grep '^  *CUDA0:' >/dev/null; then
        build_dir=$vendor_dir/build-jetson-${jetson_sm/./}-$jetson_driver
    fi
    llama=$build_dir/bin/llama-server
    jetson_build_marker=
    if (( ${#jetson_args[@]} )); then
        projector_patch=$here/scripts/llama-cpu-projector-mmap.patch
        projector_patch_sum=$(sha256sum "$projector_patch")
        jetson_build_marker=$build_dir/.phosphor-projector-${projector_patch_sum%% *}
    fi
    if [[ ! -x "$llama" || ( -n "$jetson_build_marker" && ! -f "$jetson_build_marker" ) ]]; then
        jobs=$(nproc)
        if (( jobs > 4 )); then jobs=4; fi
        jobs=$("$python" "$here/scripts/context_size.py" --compile-jobs "$jobs")
        headless_patch=$here/scripts/llama-headless-ui.patch
        if ! git -C "$vendor_dir" apply --reverse --check "$headless_patch" 2>/dev/null; then
            git -C "$vendor_dir" apply "$headless_patch" ||
                fail "the Phosphor headless patch cannot be applied to the pinned llama.cpp sources"
        fi
        if [[ -n "$jetson_build_marker" ]] &&
                ! git -C "$vendor_dir" apply --reverse --check "$projector_patch" 2>/dev/null; then
            git -C "$vendor_dir" apply "$projector_patch" ||
                fail "the Phosphor CPU projector patch cannot be applied to the pinned llama.cpp sources"
        fi
        PHOSPHOR_LLAMA_HEADLESS=1 OMNI_MODEL='' LLAMA_CPP_BUILD_DIR="$build_dir" LLAMA_CPP_BUILD_JOBS="$jobs" \
            bash "$sources/qwen_omni_adapters/scripts/build_llama_cpp.sh" "$vendor_dir"
        if [[ -n "$jetson_build_marker" ]]; then touch "$jetson_build_marker"; fi
    fi
fi
llama=$(command -v "$llama") || fail "llama-server is missing"
# Compile a CPU-only activation reader against the exact installed native GGUF runtime.
if ! PYTHONPATH="$code:$sources/neural_commits/src:$sources/neural_commits_bridge/src" "$voice_python" \
        "$code/scripts/prepare_neural_commits.py" --root "$root" --sources "$sources" --llama "$llama" \
        --model "$weights/backplane/model-q4_k_m.gguf" --voice-python "$voice_python" --pins "$here/sources.lock.json"; then
    echo "Neural Commits native learning is unavailable on this runtime; normal episodic memory remains available." >&2
fi
if [[ "$prepare" == yes ]]; then
    printf 'Phosphor is prepared at %s\n' "$root"
    exit 0
fi

config=$root/service.env
unit_dir=${XDG_CONFIG_HOME:-$HOME/.config}/systemd/user
unit=$unit_dir/phosphor.service
recover_failed=no
if [[ "$upgrade" == yes ]] &&
        systemctl --user is-enabled --quiet phosphor.service &&
        systemctl --user is-failed --quiet phosphor.service; then
    recover_failed=yes
fi
mkdir -p "$unit_dir"
generated=$(mktemp "$root/service.env.XXXXXX")
for key in code sources state profile microphone speaker channels channel context gpu use_broker performance_profile performance_profile_explicit \
    llama tools_python voice_python talker_python weights; do
    printf '%s=%q\n' "$key" "${!key}"
done > "$generated"
declare -p jetson_args camera >> "$generated"
changed=no
if ! cmp -s "$generated" "$config"; then mv -T "$generated" "$config"; changed=yes
else unlink "$generated"; fi
systemd_arg() {
    local value=${1//\\/\\\\}
    value=${value//\"/\\\"}
    value=${value//%/%%}
    value=${value//\$/\$\$}
    printf '"%s"' "$value"
}
generated=$(mktemp "$unit_dir/.phosphor.XXXXXX")
cat > "$generated" <<UNIT
[Unit]
Description=Phosphor voice and tool harness
After=pipewire-pulse.service pulseaudio.service
StartLimitIntervalSec=30min
StartLimitBurst=2

[Service]
Type=exec
ExecStart=/bin/bash $(systemd_arg "$code/scripts/supervise_service.sh") $(systemd_arg "$config")
ExecStopPost=/usr/bin/python3 $(systemd_arg "$code/sophon_harness/control.py") stop-managed-prism $(systemd_arg "$root")
Restart=on-failure
RestartSec=5
TimeoutStopSec=20
MemoryMax=90%

[Install]
WantedBy=default.target
UNIT
if ! cmp -s "$generated" "$unit"; then mv -T "$generated" "$unit"; changed=yes
else unlink "$generated"; fi
timer_install=$("$python" "$code/sophon_harness/control.py" install-desktop \
    --runtime-python "$voice_python" --sources "$sources" --data-home "${XDG_DATA_HOME:-$HOME/.local/share}" \
    "$root" "$code" "${XDG_CONFIG_HOME:-$HOME/.config}" "$runtime_version" "${install_request[@]}")
systemctl --user daemon-reload
if ! "$python" "$code/sophon_harness/control.py" ensure-tray "$root" --refresh; then
    printf "Phosphor desktop indicator could not start. See systemctl --user status phosphor-tray.service.\n" >&2
fi
if [[ "$timer_install" == new ]]; then systemctl --user enable --now phosphor-update.timer
else systemctl --user try-restart phosphor-update.timer; fi
managed_restart=no
if [[ "$weights" == "$root/weights" && -f "$weights/.restart-pending" ]]; then
    managed_restart=yes
fi
if [[ "$changed" == yes || "$managed_restart" == yes ]]; then
    # Intentional updates must not consume the crash-loop start allowance.
    unlink "$state/voice.ready" 2>/dev/null || :
    if systemctl --user is-active --quiet phosphor.service; then
        systemctl --user reset-failed phosphor.service
        systemctl --user try-restart phosphor.service
    fi
fi
if [[ "$upgrade" == no || "$recover_failed" == yes ]]; then
    if systemctl --user is-failed --quiet phosphor.service; then
        systemctl --user reset-failed phosphor.service
    fi
    systemctl --user start phosphor.service
elif ! systemctl --user is-active --quiet phosphor.service; then
    "$python" "$here/scripts/prune_runtime_cache.py" "$root" || :
    printf 'Phosphor %s installed.\n' "$runtime_version"
    exit 0
fi
ready_attempts=780
if (( ${#jetson_args[@]} )); then ready_attempts=1050; fi
for ((attempt=0; attempt<ready_attempts; attempt++)); do
    if [[ -f "$state/voice.ready" ]] && systemctl --user is-active --quiet phosphor.service; then
        # This worker loaded the refreshed managed bundle. The updater must not restart it again.
        if [[ "$managed_restart" == yes ]]; then
            unlink "$weights/.restart-pending" 2>/dev/null || :
        fi
        if [[ "$upgrade" == no ]]; then
            systemctl --user enable phosphor.service
        fi
        "$python" "$here/scripts/prune_runtime_cache.py" "$root" || :
        printf 'Phosphor is listening. Speak into your microphone. Run phosphor logs to watch the service.\n'
        exit 0
    fi
    if systemctl --user is-failed --quiet phosphor.service; then break; fi
    sleep 1
done
if [[ "$upgrade" == no ]]; then systemctl --user stop phosphor.service; fi
journalctl --user-unit phosphor.service -n 30 --no-pager >&2 || :
fail "the voice service did not reach microphone readiness. Run phosphor logs for details."
