<!-- SPDX-License-Identifier: AGPL-3.0-or-later -->
<!-- SPDX-FileCopyrightText: 2026 dogfooter and contributors -->
<!-- AGPL section 7(b) attribution applies. See NOTICE. -->
English · [한국어](guide.ko.md) · [日本語](guide.ja.md) · [繁體中文](guide.zh-TW.md) | [README](../README.md)

# Guide

## Folders and disk

- `setup` installs three separate environments from hash-pinned lists under `env/`: the screen (Python 3.12), person tracking and pose estimation (Python 3.11 each). It runs `uv pip check` and imports the packages. Models are separate. `setup --dry-run` only shows the space it expects to use.
- The data folder is `%LOCALAPPDATA%\video-to-animation` on Windows and `$XDG_DATA_HOME/video-to-animation` or `~/.local/share/video-to-animation` on Linux and macOS. To use another drive, set `VTA_HOME` to a dedicated absolute path outside the source folder before setup, and use the same value every time.
- The free space figures (14 GiB on Windows, 21 GiB on Linux, 5 GiB on macOS, 2 GiB for the screen only) are estimates that include packages and temporary caches. `VTA_JOBS_DIR` moves the job folder.
- If an executable is not found, copy `config.example.json` to `config.json` in the data folder and enter the absolute path for each program.
- On Ubuntu 24.04, MediaPipe needs `libgles2` (`libGLESv2.so.2`) and EGL, and Blender's EEVEE render needs OpenGL. Without a display, software rendering can be much slower. Under WSL2, check both the virtual disk and the Windows drive that holds it.

## Models and checks

Request access on the [SAM 3D Body model page](https://huggingface.co/facebook/sam-3d-body-dinov3) with your own account and wait for approval. Sign in with the installed Hugging Face CLI through its interactive prompt. Keep your token out of command lines, the source folder and configuration files. If you changed `VTA_HOME`, use the `hf` under that folder.

- `models` checks the size, SHA-256, source revision and files in the [manifest](../models/manifest.json) and the [additional list](../models/added.json), downloads only what is missing or damaged, and computes the rest pose and the face data locally from the checked MHR file. Run it once more after updating to a new version.
- `models --check-access` confirms that your account may download the pinned checkpoint. `models --public-only` prepares SAM 2 and MediaPipe only. `models --offline` checks files without the network.
- `doctor` checks the GPU and driver, GPU memory, RAM, disk, models, each environment with CUDA, FFmpeg, and Blender reading and rendering FBX. On a Mac it checks the chip, the macOS version and a small computation on the GPU instead of the driver, GPU memory and CUDA. `doctor --quick` skips the per-environment computation and rendering. `--json` and `--frames 90` are available. The exit code is 2 when something is missing.
- The screen reads the PC status when it starts, so restart the app after installing something.

## GPU conversion

Tracking (SAM 2) and pose estimation (SAM 3D Body) run one after the other in separate processes, and each process ends after its step. 4,096 MiB of free GPU memory is recommended. You can start with less, but conversion may slow down or run out of memory; the screen says so and offers **Test 2 seconds**. The older `--experimental-gpu` option is still accepted.

Tracking computes in FP32. In the pose model only weights that can be restored exactly are stored in 16 bits. With native BF16, some linear layers multiply the rounded input and the remainder separately in BF16 and add them in FP32; without it they compute in FP32.

On a Mac both models compute in FP32 on the GPU, and the MHR body model runs on the CPU because it needs FP64. The GPU shares the Mac's memory, so close other large apps first. The result is not identical to that of a Windows PC, because FFmpeg reads and writes the video a little differently there. In our test most joints were within 2 cm, but a limb that was hard to read differed by up to 19 cm for a few frames.

## Preparing the video

- Opening a file with **Choose file**, dropping it, or pasting a copied file on the first screen with Ctrl+V (⌘V on a Mac) stores a copy in this PC's job folder. When you enter the address of a video, **Fetch** asks the site, and the places it redirects to, directly from this PC. Use only videos you may download and use. Page addresses, playlists and pages that need a login are not supported.
- Only direct HTTPS (port 443) links to public addresses are accepted, with at most three redirects and 12 requests a minute including them. Addresses and sign-in details are not saved in job records. The name of the video (the file name, or the last part of the address, without its extension) stays on this PC for **Recent jobs** and the names of saved files.
- A video can be up to 512 MiB and five minutes long, with a longest edge of 4,096 pixels and at most 4,096 × 2,160 pixels. The video track of MP4, MOV, WebM, Matroska and OGV files is checked with FFmpeg. The five minutes is the length of the picture, so longer sound does not count. A download from an address has a 120 second limit; a file from this PC is only cut off when nothing arrives for a while. The check gets 45 seconds plus four seconds for each second of video, and preparing a clip 300 seconds.
- Drag the two handles on the timeline to set the part you want, then select **Pick people**. With the keyboard, the arrow keys move a focused handle by one frame, or by ten with Shift. For a video with cuts, the scene numbers above the timeline work as well. When a video is longer than 40 seconds, the thin line at the top moves the view, and so does holding a handle at the end of the timeline. You can come back later with **Change the part**; the people you picked stay unless you move it.
- One conversion covers up to 20 seconds or 600 frames, whichever comes first, scaled to a longest edge of 1,920 pixels and at most 60 frames a second. If every frame is in the video twice, only one of each pair is kept. A stopped range can be prepared again.
- Click the person in the preview. With the keyboard, Tab into the video, move the marker with the arrow keys (hold Shift for larger steps) and press Enter. If another person overlaps, choose **Exclude someone** and click them in the same frame.
- Copies that never became a job are removed after an hour, or at the next start. A job keeps its input copy and results until you delete it from **Recent jobs**. Your original file is never changed.

## While it converts

- After a finished conversion, the time each step took is written to `speed.json` in the data folder. From then on you see an estimate while you choose the part and the people. It holds the times of the last ten conversions and nothing about the videos.
- When you open a video, the program starts preloading the model files needed for conversion into memory. It reads only while there is spare memory, and stops if you delete the job or close the program. The `ahead` folder in the data folder records which files to preload, without storing any video information.
- During the conversion you see the overall progress, the time left, when it ends and what is being done. The tab title shows the progress and the time left as well. Loading a model can take much longer at one time than at another, so the time left can go up or down on the way. When it takes far longer than expected, “Working out the time left” is shown instead of a time.
- Select **Tell me when it is done** and allow notifications when the browser asks. You are then told when the conversion ends or stops while you look at another window. Keep the tab open.
- If you close the tab, the conversion goes on as long as the program is running. Open the address again to get back to it.
- While a conversion runs, the program keeps a Windows PC or Mac from going to sleep on its own. The screen still turns off as usual. Keep a laptop plugged in, because it can still go to sleep on battery.
- Meanwhile you can select the name at the top left, open the next video and choose its part and people. Select **Start conversion** too and it runs after the current one. **Converting 41%** at the top takes you back to the running job.

## Several people

**Pick.** Click each person you want in the frame. Each gets a numbered pin; click a pin or its chip ✕, or press Backspace, to remove one. You can pick up to nine people. **Find people automatically** draws a box around everyone it finds in that frame; click a box to add or remove that person. Picking one person works the same as a single-person conversion. Before converting, if a spot you clicked is not on any person found in that frame, the tool asks whether to pick again or convert anyway (this also applies to the two-second test). It does not block you, since unusual poses can be missed, and it starts without asking if the search fails or takes more than twenty seconds. A result converted anyway includes a one-line warning.

**Convert.** SAM 2 follows everyone together and the tool checks separately whether numbers swapped when people crossed or hid each other. Doubtful spans appear as ranges to review. Each person is then cropped (everyone else greyed out) and converted one after another, so GPU memory only needs to fit one. If one fails the others continue, and afterwards **Rerun only the failed** converts just those.

**Stage.** Everyone is placed by their position, heading and frame number in the original video. Camera movement is estimated from the background, the floor is assumed flat, and the focal length is assumed to be 0.714 × the frame width. Planted feet are locked per person, and fully hidden spans are filled from the poses before and after.

**Results.** Each person gets an FBX with movement, an in-place FBX and a contacts JSON file. You also get `stage.fbx`, which holds everyone in one place (a `Person<number>` armature for each person; Z up, X right, Y away from the camera, in metres), a side-by-side comparison video and a single ZIP archive of everything.

**Disk.** Each person's intermediate files are deleted as soon as that person is finished, so you only need the working space for one person plus about 48 MiB + 192 KiB per frame for each additional person. The screen shows the required space before you start, and the conversion does not begin if there is not enough. Conversion time scales with the number of people, so try a 3 to 5 second clip first.

**Limits.** If someone is hidden for a long time or heavily overlapped, the tool may lose track of them or fill the gap from the poses before and after. People in similar clothes can swap numbers. Motions cannot be joined across a scene cut. Floor positions are less accurate when people leave the frame, sit or lie down, or when the camera shakes or zooms heavily. Everyone must be picked in the same frame.

## Fingers

**Choosing it.** Choose **Body, fingers and face** on the screen where you pick people. The FBX with movement and the in-place FBX then have 15 finger bones per hand. With several people it applies to everyone, and the stage FBX has fingers too. The bones have the same names as on Mixamo characters, for example `LeftHandIndex1`. In Unity 6, switching the rig to Humanoid mapped the fingers automatically. An FBX converted with **Body only** has no finger bones and no expressions.

**How they are read.** After pose estimation, SAM 3D Body looks at both hands once more, enlarged, in every frame. Above 40 fps it reads every other frame and fills in the ones between. The wrists follow the enlarged view as well, so the twist of the forearms and the direction of the hands differ a little between a result with fingers and one without. The rest of the body moves the same.

**Where they could not be read.** A hand is not read when it is hidden, blurred, or smaller than about 50 pixels on a side. A gap of up to 0.35 seconds is filled by blending the hand shapes before and after it. A longer gap gets the rough hand shape from pose estimation. The result screen shows the percentage read for each hand.

**Converting again.** For a job with one person, you can add or drop just the fingers and the face and convert again. If the range and the person stay the same, the previous tracking and pose results are reused, so it finishes that much sooner. A job with several people is converted again from the start.

## Face

**What you get.** With **Body, fingers and face**, the mannequin's face has 52 animated expression values. They use the same names as iPhone face tracking (ARKit), such as `jawOpen` and `mouthSmileLeft`. You can also download the same values as a **Face CSV**, in the format saved by the Live Link Face app. With several people there is one CSV per person, and the stage FBX has the expressions as well.

**On your own character in Unity.** The face of the character needs blend shapes with the ARKit names. Put `unity/FaceToClip.cs` from this repository in the `Assets/Editor` folder of your Unity project and open **Tools > Video to Animation > Add Face to Clip**. Set the character, the animation clip and the face CSV, and press **Make Clip** to get a new clip that includes the expression. The original clip is not changed.

**How it is read.** After the fingers are read, the head is cropped out of every frame and MediaPipe finds 478 points on the face. SAM 3D Body's face model is fitted to those points to work out how far the jaw, lips, eyes and eyebrows have moved, and the result is smoothed and turned into the 52 values. Each person's neutral face is subtracted. The direction of the head is not part of the values and is carried by the head bone.

**Where it could not be read.** The face is not read when it is less than 28 pixels high, turned more than 70 degrees to the side, or when a hand or an arm covers an eye, an eyebrow or the lips. A gap of up to 0.5 seconds is filled by blending the expressions before and after it. In a longer gap the face goes back to rest. When the face is turned to the side, the hidden half moves like the visible one. The result screen shows the percentage read.

**Limits.** A smile with the teeth together sometimes comes out as a smile with the mouth slightly open. In a video where the face is small, the eyebrows move less and the eyes often look straight ahead. The tongue is not read.

## Using the mannequin in Unity

You do not need these settings if you only apply the motion to your own character. To display the mannequin itself, select the converted FBX and change its import settings as follows. This was verified in Unity 6000.4.

1. In the **Materials** tab, click **Extract Textures** and choose a folder inside `Assets`. Without this, the mannequin appears completely white.
2. Set the **Texture Type** of the six extracted textures whose names end in `-n` to **Normal map**.
3. With a **Humanoid** rig, the ponytail and the helper bones in the elbows and sleeves do not move. In the **Animation** tab, expand **Mask**, set **Definition** to **Create From This Model**, check `Ponytail1` to `Ponytail5`, `LeftElbow`, `RightElbow`, and the four bones `LeftSleeve1` to `RightSleeve2` under **Transform**, and click **Apply**. With a **Generic** rig, they move without this.
4. The sheen of the skin in the previews is not part of the FBX. For the same look, use the skin shader of your engine and something bright for it to reflect.

## Results and review

**Stop** keeps what was checked. **Resume** reuses finished tracking, pose chunks of 20 frames and the fingers read so far for the same input; if it stopped during tracking, tracking starts again. When a person is hidden or the shot changes, look at the marked place and pick again or shorten the clip.

Compare the input and the result side by side, then save the files. Their names start with the name of the video, as in `Morning walk_motion.fbx`. Blender reads both FBX files back and checks the frame count, frame rate and bone positions within 1 mm. That 1 mm is how much bones move through export and import, not how close the pose is to the person in the video. Check hidden arms, feet and fast turns.

Selecting a range under **Ranges to review** jumps to its first frame. Ranges that overlap or nearly touch are joined, and one that covers most of the clip reads “The whole video”. If the mannequin render fails, a skeleton comparison is shown when possible and the checked FBX and JSON can still be saved; **Rebuild preview only** renders again without repeating tracking or export. Request formats are in the [local API](local-api.md) (Korean).

## Checks for contributors

`setup --test` also installs the test tools. Run `python -B -m pytest -p no:cacheprovider tests` with that Python, and `node --test tests/stage.test.mjs` for the screen state. Keep personal files and caches out of the source folder.

With pytest, Playwright for Python, Chromium, FFmpeg and ffprobe, `python -B tests/check_web.py` checks the browser flow against a temporary local server. After full setup, `python -B tests/check_gpu_web.py` converts a three second mannequin video on the GPU from upload to saved files and keeps the records under `gpu-check-*` in the job folder.

`python -B tools/check_public_tree.py` checks the reviewed file list and hashes, paths, addresses, secret patterns, binary files, and the source ZIP served by the web app; add `--history` to check Git commit history. After reviewing a change, `--refresh` updates the hashes of existing text files only. Add new files and binaries to `tools/public-files.json` manually.
