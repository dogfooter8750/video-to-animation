<!-- SPDX-License-Identifier: AGPL-3.0-or-later -->
<!-- SPDX-FileCopyrightText: 2026 dogfooter and contributors -->
<!-- AGPL section 7(b) attribution applies. See NOTICE. -->
# Set up Video to Animation with a coding agent

Run from the checkout root as the current user. Use **native Windows 11** by default on Windows. If the user chose WSL2, stay inside the same Linux distribution for setup, login, downloads and launch. Keep the same environment across commands, even when switching terminals. On a Mac, use a terminal that does not run under Rosetta.

Work through **preflight → setup → human approval and login → models → doctor → start --no-browser → local check**. Run one step at a time. Stop on failure, fix the cause and retry that step. Before preflight, tell the user which GPU checks are planned. Preflight reads GPU status, full diagnosis runs small GPU operations, and a video trial runs inference.

## 1. Preflight

Use the block for the chosen OS. Keep an existing `VTA_HOME` only if it is a dedicated, writable, absolute local directory **outside** this checkout. Otherwise choose a fresh directory on a suitable volume and set the variable before setup. The blocks fill in defaults for an unset variable. Never point setup at an unrelated environment. It synchronizes packages. Keep separate data directories for Windows and Linux.

### Windows · PowerShell

```powershell
if (!$env:VTA_HOME) { $env:VTA_HOME = Join-Path $env:LOCALAPPDATA 'video-to-animation' }
$env:VTA_HOME
$env:TEMP
$env:OS
[Environment]::OSVersion.Version
$env:PROCESSOR_ARCHITECTURE
[math]::Round((Get-CimInstance Win32_ComputerSystem).TotalPhysicalMemory / 1GB, 2)
Get-PSDrive -PSProvider FileSystem | Select-Object Name,Free
Get-Command uv,nvidia-smi,ffmpeg,ffprobe,curl.exe | Select-Object Name
uv --version
nvidia-smi --query-gpu=index,name,driver_version,compute_cap,memory.total,memory.free --format=csv,noheader,nounits
ffmpeg -hide_banner -encoders 2>&1 | Select-String '^\s*V\S*\s+libx264\s'
ffprobe -version
$blender = (Get-Command blender -ErrorAction SilentlyContinue).Source
if (!$blender) { $blender = (Get-Item "$env:ProgramFiles\Blender Foundation\Blender *\blender.exe").FullName }
foreach ($exe in $blender) { (& $exe -b --version)[0] }
curl.exe --version
```

Expect Windows_NT, Windows 11 (build 22000 or later) and AMD64. `Free` is in bytes. Divide by 1,073,741,824 for GiB. To choose a different location, assign `$env:VTA_HOME` the full path and check that drive. If WSL was requested, use `wsl.exe --list --verbose` in Windows to confirm version **2** next to the chosen distribution, then use the Linux block there. Check free space on the Windows volume backing the distribution as well.

### Linux x86-64 · including Ubuntu on WSL2

```sh
export VTA_HOME="${VTA_HOME:-${XDG_DATA_HOME:-$HOME/.local/share}/video-to-animation}"
printf '%s\n' "$VTA_HOME"
uname -smr
head -3 /etc/os-release
grep MemTotal /proc/meminfo
parent="$VTA_HOME"
while [ ! -d "$parent" ]; do parent=$(dirname "$parent"); done
df -Pk "$parent" "$HOME" "${TMPDIR:-/tmp}"
if [ -x /usr/lib/wsl/lib/nvidia-smi ]; then export PATH="$PATH:/usr/lib/wsl/lib"; fi
for tool in uv nvidia-smi ffmpeg ffprobe blender curl; do command -v "$tool"; done
uv --version
nvidia-smi --query-gpu=index,name,driver_version,compute_cap,memory.total,memory.free --format=csv,noheader,nounits
ffmpeg -hide_banner -encoders 2>&1 | grep -E '^[[:space:]]*V[^[:space:]]*[[:space:]]+libx264[[:space:]]'
ffprobe -version | head -1
blender -b --version | head -1
curl --version | head -1
```

Expect Linux and x86_64. Verify every tool appears and produces its expected output even if the last command succeeds. Ubuntu 24.04 on WSL2 was tested. Use a Linux filesystem for the environments. Divide MemTotal and available 1K blocks by 1,048,576 for GiB. If needed, export `VTA_HOME` with a different absolute path and repeat the space checks.

### macOS 15 or later · Apple silicon

If Blender was downloaded and never opened, ask the user to open it once and confirm. macOS asks before an app from the internet runs for the first time, and only the user should answer.

```sh
export VTA_HOME="${VTA_HOME:-${XDG_DATA_HOME:-$HOME/.local/share}/video-to-animation}"
printf '%s\n' "$VTA_HOME"
uname -sm
sw_vers -productVersion
sysctl -n machdep.cpu.brand_string hw.memsize
parent="$VTA_HOME"
while [ ! -d "$parent" ]; do parent=$(dirname "$parent"); done
df -Pk "$parent" "$HOME" "${TMPDIR:-/tmp}"
for tool in uv ffmpeg ffprobe curl; do command -v "$tool"; done
ffmpeg -hide_banner -encoders 2>&1 | grep -E '^[[:space:]]*V[^[:space:]]*[[:space:]]+libx264[[:space:]]'
/Applications/Blender.app/Contents/MacOS/Blender -b --version | head -1
```

Expect Darwin and arm64, macOS 15 or later and a chip named Apple. `x86_64` means an Intel Mac, which is not supported, or a terminal under Rosetta. `hw.memsize` is in bytes. Divide by 1,073,741,824 for GiB.

### Decide whether to proceed

| Check | Pass condition and action |
| --- | --- |
| Storage | For a new installation allow **14 GiB Windows / 21 GiB Linux / 5 GiB macOS** for setup, **3.8 GiB** more for models and sources, then **16 GiB** free for a 600-frame job. On one drive budget at least 33.8 / 40.8 / 24.8 GiB respectively **plus headroom**. Also allow about 1 GiB of system temp space and room for tool downloads. Check the work volume separately if `VTA_JOBS_DIR` is set. If short, **stop**. Let the user choose another location or decide what to delete. Never clean up their files automatically. |
| RAM and GPU | Plan for 16 GB of RAM (diagnostics require 15 GiB). On the first selected NVIDIA GPU (normally index 0), require compute capability ≥ 7.5 and driver major ≥ 580. Use a driver compatible with CUDA 13.2. Confirm with the full diagnostic. Recommend ≥ 5,900 MiB total VRAM and ≥ 4,096 MiB free. Both memory thresholds are advisory. On a Mac, require Apple silicon and macOS 15 or later. There is no driver or VRAM to check. |
| Tools | Require a working [uv](https://docs.astral.sh/uv/getting-started/installation/), [FFmpeg and ffprobe](https://ffmpeg.org/download.html), an encoder named exactly `libx264`, [Blender 5.1 or later](https://download.blender.org/release/) and curl for the HTTP check. Expect a version from each version check and an actual encoder row. Ubuntu needs `libgles2` for MediaPipe and working OpenGL for Blender. Setup and doctor exercise these dependencies. On a Mac, `brew install uv ffmpeg` is enough for the first two. If Windows has several versions of Blender and none is on PATH, the tool uses the oldest one from 5.1 on. |
| Missing prerequisites | Resolve paths in this session or use official user-level packages within the user's authorization. Recheck each missing tool. **Stop and hand off** driver installation, reboot, UAC, sudo and any other elevation to the user. Never elevate silently. On WSL2 the host owns the GPU driver. |

## 2. Setup

Tell the user about the checks and the download budget first. Initial setup needs internet. Use one of these commands. The PowerShell policy switch is scoped to the launcher process. Respect managed-device restrictions.

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File .\run.ps1 setup
```

```sh
sh run.sh setup
```

Check exit status immediately after each command (`$LASTEXITCODE` in PowerShell, `$?` in sh). Expect 0 and the success line in the table below. The launcher prepares UI Python 3.12 and tracking and body Python 3.11 from the checked-in locks.

## 3. Stop for the account holder

Before running `models`, ask the user to do the following **personally**. If already done, ask for confirmation of completion only.

1. Create or sign in to their own Hugging Face account. Read the [third-party terms](THIRD_PARTY_NOTICES.md), including SAM and DINOv3. Only the user may agree, request access on the [official Meta model page](https://huggingface.co/facebook/sam-3d-body-dinov3) and wait for approval. **Pause until approved.**
2. If login is needed, the user opens a private, unrecorded terminal on the same OS under the same account, sets the same `VTA_HOME` as above, and runs the matching command below. For token login, the user selects the token option if prompted and enters their own read token directly at the hidden prompt. Git credential storage is unnecessary.
   - Windows (PowerShell, human only) — `& (Join-Path $env:VTA_HOME 'env\body\Scripts\hf.exe') auth login`
   - Linux / WSL2 / macOS (human only) — `"$VTA_HOME/env/body/bin/hf" auth login`
3. Ask the user to confirm readiness without sharing credentials. Never request a token in chat, open credential files, capture the prompt or place secrets in commands, logs, config or the checkout.

Never bypass approval or terms, use another account or get weights from mirrors. Use only the official pinned sources ([main list](models/manifest.json), [additional list](models/added.json)) through the launcher. Keep weights, source caches, `mhr_rig.json`, `mhr_face.json` and other joint or face dumps local. Never commit or upload them. Never upload someone else's video.

The [Apache-2.0 joint table](mappings/mhr_skeleton.txt) ships with this checkout. It supplies only names and parent indices. The launcher computes the rest pose locally from the separately obtained SAM distribution. See [NOTICE](NOTICE) for the limited run-time permission.

## 4. Prepare, diagnose and launch

Run these **one at a time** after the human checkpoint. Inspect each result before continuing. Tell the user **before doctor** that the full offline diagnostic runs GPU probes. Start the server in a persistent terminal you can leave running.

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File .\run.ps1 models
powershell -NoProfile -ExecutionPolicy Bypass -File .\run.ps1 doctor
powershell -NoProfile -ExecutionPolicy Bypass -File .\run.ps1 start --no-browser
```

```sh
sh run.sh models
sh run.sh doctor
sh run.sh start --no-browser
```

### Success signals and elapsed times

The CLI prints Korean status text when the system's display language is Korean and English otherwise. These are measurements from one GTX 1660 SUPER PC with prepared directories and caches, including Ubuntu 24.04 under WSL2. First downloads and approval time are extra. Allow extra time on cold or busy disks.

| Command | Success | Windows | WSL2 |
| --- | --- | ---: | ---: |
| `setup` | Exit 0. Final launcher line `Installation and package checks are done. Run start to see whether this PC is ready.` (Korean: `설치와 패키지 검사가 끝났어요. start 명령으로 준비 상태를 볼 수 있어요.`) Combined streams can end with uv's `All installed packages are compatible` instead. | 62.2 s | 217.4 s |
| `models` | Exit 0. Every item passes, ending with `face  Checked` (Korean: `face  확인 완료`). Missing files are fetched and the rest pose and the face data are calculated locally as needed. | 3.8 s | 19.1 s |
| `doctor` | Exit 0. Check **all** rows as described below. The last successful row is `Pose GPU  Checked` (Korean: `자세 GPU 연산  확인 완료`). | 51.2 s | 74.5 s |
| `start --no-browser` | Stays running. Expect `http://127.0.0.1:<port>/   Press Ctrl+C to stop` (Korean: `Ctrl+C 로 종료`) and HTTP 200. No exit status while serving. The server handles Ctrl+C as normal shutdown (application return 0). | 5.66 s | 59.93 s |

After updating an existing checkout, run `models` once more before `start`. It fetches only the files that are newly needed.

The first three rows are from earlier runs. The last row shows repeat launches timed through the first local HTTP 200. Startup rechecks model files. During concurrent file checks the same step took 453.09 s on Windows and 204.65 s on WSL2. A separate Linux container with an L4 took 58.5 s for cold setup, 33.0 s to prepare pre-staged models and 76.4 s for diagnosis. A standalone Linux desktop has not been timed.

## 5. Read the diagnostic and handle failures

- For machine-readable detail, substitute `doctor --json` for `doctor` in the same launcher. This repeats the full GPU checks, so announce it first. Require `deep` and `ready` both true. Only `checks.vram` and `checks.free_vram` may be false. Every other check, including `checks.cuda_track` and `checks.cuda_body`, must be true. On a Mac the names are `checks.chip`, `checks.macos`, `checks.metal_track` and `checks.metal_body`. There is no `gpu`, `driver`, `vram` or `free_vram`, and every check must be true. A skipped (`null`) probe or `doctor --quick` leaves readiness unverified even if the exit code is 0. `access` can be `unknown` offline when all pinned gated files are already present. Check `checks.access` and the individual `models` statuses.
- Exit 2 indicates a failed check or command error. Read the failed rows even if the last one passed. For disk, cache or temp failures recheck those volumes. For login or access failures return to the account holder. For a missing or damaged file, inspect `models --offline` (inventory only, exit 2 if incomplete), then retry `models` after approval. Stop on persistent source or hash mismatches. Never disable verification. If loading the rig fails, check the pinned body environment with `setup` and retry `models`. Avoid manually upgrading PyTorch, which has broken TorchScript loading in the past.
- For low VRAM ask the user to close unneeded GPU apps, then use **Check memory again**. Older launchers needed `start --no-browser --experimental-gpu`. This version accepts that flag for compatibility. The default already permits a short trial below the recommendations. Memory exhaustion or heavy slowdown remains possible. If either happens, stop, have the user close other GPU apps and resume. A shorter clip does not help, because pose estimation takes the same GPU memory at any length. On a Mac there is no **Check memory again**. Have the user close other large apps and resume.
- If `ffmpeg` fails, repeat the encoder check. `libx264rgb` alone is insufficient. Ensure the selected build includes `libx264` and its matching `ffprobe` is on PATH. Check for stale tool overrides in the data directory's `config.json` without exposing private paths. For `libGLESv2.so.2` on Ubuntu, have the user install `libgles2` if elevation is needed. Recheck Blender in background mode and rerun the failed step.
- A first WSL2 diagnosis took 570.6 s and failed FFmpeg, ffprobe and tracking. After checking both media commands it passed on retry without a settings change. Allow time for cold reads, then retry once. If it still fails, investigate the indicated tool or environment. A slow first run has no single confirmed cause.
- For a network failure, check access to the official host and the user's proxy policy. Never disable TLS or substitute a mirror. For local HTTP use the printed port and bypass proxies for `127.0.0.1` only. An unquoted wildcard can expand into filenames in sh. Do not follow redirects or expose the server to the network.

## 6. Verify and hand over

In a second terminal on the same system replace `<port>` with the actual number. Expect exit 0 and `200` after the app HTML, with no redirect or proxy page.

```powershell
curl.exe --noproxy 127.0.0.1 --fail --silent --show-error --max-time 15 --write-out '%{http_code}' 'http://127.0.0.1:<port>/'
```

```sh
curl --noproxy 127.0.0.1 --fail --silent --show-error --max-time 15 --write-out '%{http_code}' 'http://127.0.0.1:<port>/'
```

Give the user the local URL and keep the server terminal open. Use **Open example** to check playback and download the base mannequin FBX. Compare the download with [the bundled file](assets/mannequin/mannequin.fbx). The video is a result that this tool made earlier, and the file is the base mannequin without that motion, so this shows only that playback and downloads work. If approval is pending, this limited check is also possible after setup. Keep the model steps paused.

For an optional end-to-end check, **tell the user first** that this will use the GPU and save a local video copy. Proceed only with their go-ahead and their own permitted test clip. Choose the file, apply a range, click the person and choose **Test 2 seconds**. Verify both **FBX with movement** and **In-place FBX** download as nonempty files and play the expected range. Review the comparison for jumps, especially during occlusion. The Blender round-trip checks export fidelity. Inspect tracking accuracy separately. To check several people as well, use a clip where two or three people are visible on the first frame, click each of them (or press **find people** and confirm the boxes), and expect a per-person row with progress such as "2 of 3", then per-person FBX files, one stage FBX and one ZIP. Warn the user that each extra person adds about one more single-person conversion of GPU time. Review the marked spans where people cross or hide each other.

Report the selected OS, data location, pass/fail results, VRAM warnings (Windows and Linux), local address and which FBX check actually ran. State any pending human actions. The user can stop the server with Ctrl+C.
