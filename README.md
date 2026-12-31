<!-- SPDX-License-Identifier: AGPL-3.0-or-later -->
<!-- SPDX-FileCopyrightText: 2026 dogfooter and contributors -->
<!-- AGPL section 7(b) attribution applies. See NOTICE. -->
English · [한국어](README.ko.md) · [日本語](README.ja.md) · [繁體中文](README.zh-TW.md)

# Video to Animation

Turn the movement of the people in a video into humanoid FBX animations, on your own PC.

Pick one person, or up to nine in the same shot. Each gets an FBX with movement and an in-place FBX. With several people you also get one stage FBX that keeps their formation. With **Body, fingers and face**, the fingers and the face move too, and you also get the expression as a CSV file.

## Results

Left: the input clip. Right: the default mannequin with the motion this tool made. Click a picture to open the MP4. Sources and licenses are in [CREDITS.md](CREDITS.md).

[![A tricking move and the mannequin doing the same](docs/media/tricking.webp)](docs/media/tricking.mp4)

### Five people

[![Five people practising a dance and five mannequins](docs/media/bigstar-group.webp)](docs/media/bigstar-group.mp4)

Source: ["달빛소나타 안무 연습 영상 - 빅스타"](https://www.youtube.com/watch?v=T4vr8mA4hoY) · Brave Entertainment · [CC BY 3.0](https://creativecommons.org/licenses/by/3.0/) · Sound removed, trimmed and placed beside the mannequin video.

### Fingers and face

[![A person dancing as if singing into a microphone, and the mannequin with the same expression](docs/media/face-song.webp)](docs/media/face-song.mp4)

[![A dancer and the mannequin with the same finger shapes](docs/media/fingers-dance.webp)](docs/media/fingers-dance.mp4)

Converted with **Body, fingers and face**. The picture is cropped so the hands and the face are easy to see. The source footage comes from Mixkit.

### More action

The source footage comes from Mixkit.

[![Breaking on a white background and the mannequin](docs/media/breaking-white.webp)](docs/media/breaking-white.mp4)

[![Breaking under pink light and the mannequin](docs/media/breaking-pink.webp)](docs/media/breaking-pink.mp4)

[![A flip on the beach and the mannequin](docs/media/beach-flip.webp)](docs/media/beach-flip.mp4)

## What you need

- On Windows or Linux, an NVIDIA GPU with CUDA compute capability 7.5 or later and driver 580 or later. We recommend 6 GB of GPU memory or more.
- On a Mac, Apple silicon (M1 or later) with macOS 15 or later. Intel Macs are not supported.
- 16 GB of RAM or more.
- Free disk space: about 14 GiB on Windows, 21 GiB on Linux or 5 GiB on a Mac for setup, 3.8 GiB for models and sources, and about 16 GiB for a 600-frame job plus temporary space.
- Approved access to [SAM 3D Body](https://huggingface.co/facebook/sam-3d-body-dinov3) with your own Hugging Face account. Read the [model terms](THIRD_PARTY_NOTICES.md) first.
- [uv](https://docs.astral.sh/uv/getting-started/installation/), [FFmpeg with libx264 and ffprobe](https://ffmpeg.org/download.html) and [Blender 5.1 or later](https://www.blender.org/download/). On a Mac with [Homebrew](https://brew.sh/), `brew install uv ffmpeg` installs the first two. After moving Blender to Applications, open and close it once, because macOS asks for confirmation the first time you open an app downloaded from the internet.

Tested on Windows 11 x64 and on Ubuntu 24.04 under WSL2 with a GTX 1660 SUPER, and in a Linux container with an NVIDIA L4. Windows with an RTX card and a separate Linux desktop are untested. In an earlier build, both GPU steps also finished on an NVIDIA A10 with PyTorch limited to 4 GiB of GPU memory. Also tested on a MacBook Pro with an M3 Pro (18-core GPU, 36 GB of memory) and macOS 27.2.1. Macs with other chips or less memory are untested. On Windows, Blender 5.1.1, 5.2.6 and 5.3.1 wrote the same motion into the FBX files. The Mac had Blender 5.2.2. Finger and face extraction was tested on Windows and on this Mac.

## Get it

```sh
git clone https://github.com/dogfooter8750/video-to-animation
cd video-to-animation
```

Or choose **Code → Download ZIP** on the repository page and unpack it.

## Install and run

The first setup needs internet access. Open a terminal in the source folder.

### Windows PowerShell

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File .\run.ps1 setup
& "$env:LOCALAPPDATA\video-to-animation\env\body\Scripts\hf.exe" auth login
powershell -NoProfile -ExecutionPolicy Bypass -File .\run.ps1 models
powershell -NoProfile -ExecutionPolicy Bypass -File .\run.ps1 doctor
powershell -NoProfile -ExecutionPolicy Bypass -File .\run.ps1 start
```

### Linux, WSL2 or macOS

```sh
sh run.sh setup
"${VTA_HOME:-${XDG_DATA_HOME:-"$HOME/.local/share"}/video-to-animation}/env/body/bin/hf" auth login
sh run.sh models
sh run.sh doctor
sh run.sh start
```

The browser opens by itself. Press Ctrl+C in the terminal to stop.

To look around before downloading any models, run `setup --ui-only` and `start`, then choose **Open example**.

After updating to a new version, run `models` once more. It downloads only the files that are newly needed.

Using a coding agent? Ask it to read [AGENT_SETUP.md](AGENT_SETUP.md). Folders, login and checks are explained in the [guide](docs/guide.md).

## Convert a clip

1. Select **Choose file** or drop in a video you have permission to use: MP4, MOV, WebM, MKV or OGV, up to 5 minutes and 512 MiB.
2. Drag the two handles on the timeline to set the part you want, then select **Pick people**. One conversion covers up to 20 seconds or 600 frames.
3. Click the person to follow. Click more people to convert them together. If no person is found where you clicked, the tool asks before starting whether to pick again or convert anyway.
4. Choose **Body, fingers and face** if you also need the fingers and the expression. The conversion then takes about twice as long.
5. Try **Test 2 seconds** first, or select **Start conversion**. The page shows the overall progress and the time left.
6. Compare the result with the input, check the marked frames, and save the files.

For more details, see [preparing videos](docs/guide.md#preparing-the-video) and [several people](docs/guide.md#several-people).

## What it does not do well

- Short jumps come out lower than they really are.
- The tracker can lose the person on fast spins, at a cut or when people cross.
- Hidden limbs and feet outside the frame are estimated. Rolls, upside-down moves and fast wrist movements can be misread.
- Fingers may not be read when a hand is hidden by a sleeve or the body, blurred by fast movement, or small in the picture. Those parts get a rough hand shape instead.
- The expression is not read where the face is small, turned to the side or away, or hidden by a hand or an arm. The tongue is never read.
- When several people wear similar clothes, their assigned numbers can swap partway through. Check the marked ranges.
- It takes time. On a Windows PC with a GTX 1660 SUPER (6 GiB) while other tasks were running, converting one person in a 4 to 10 second clip took 8 to 33 minutes, and five people in a 7.5-second clip took about 60 minutes of compute time. Including fingers and face takes about twice as long. On the M3 Pro, also with other tasks running, one person in a 2-second clip at 60 fps took about 6 minutes.

See [measured times](docs/measurements.md).

## Your files

The app saves a copy of the video and the results on this PC. If you enter a direct video URL, this PC downloads the file straight from that site. **Delete** in **Recent jobs** removes that job's copy and results. Your original video file is not deleted.

To report a security problem, see [SECURITY.md](SECURITY.md).

## License

Anyone may use this tool's own code free of charge, including commercially, under [GNU AGPL 3.0 or later](LICENSE). There is no warranty.

[NOTICE](NOTICE) grants an AGPLv3 section 7 permission to combine marked project code at run time with the listed Meta components you obtain separately and lawfully. It does not authorize joint distribution or waive source or attribution obligations. See the [permission and joint table terms](THIRD_PARTY_NOTICES.md#additional-permission-for-run-time-combination). It applies only when you use SAM 3D Body and DINOv3, obtained separately, at run time.

- If you distribute a modified version, give its complete corresponding source to the recipients under the AGPL. If people use your modified version over a network, offer all of them that version's source at no charge through a prominent link. The original repository address alone does not cover your changes.
- Under the AGPL section 7(b) term in [NOTICE](NOTICE), keep this attribution in the covered material. Where legal notices are shown, keep it on that screen or license page. No new screen or advertising is required.

  > video-to-animation by dogfooter
  >
  > https://github.com/dogfooter8750/video-to-animation

- `blender/` is licensed under [GNU GPL 3.0 or later](LICENSES/GPL-3.0-or-later.txt). `unity/` uses [Apache-2.0](LICENSES/Apache-2.0.txt). Separately downloaded models and packages keep [their own terms](THIRD_PARTY_NOTICES.md).
- Ordinary FBX files and videos made with this tool carry no source or attribution duty from the above. Check the rights to any footage, characters and models you use.
- Every converted FBX contains the mannequin. Its head is based on Google's [GNM Head](https://github.com/google/gnm) (Apache-2.0) and its hands on Meta's [MHR](https://github.com/facebookresearch/MHR) (Apache-2.0). The face was generated with AI and is not a real person. If you distribute the mannequin, include the Apache-2.0 notice given in [NOTICE](NOTICE). This does not apply to the motion and expression values retargeted to your own character.
- The result videos on this page are not under the AGPL. See [CREDITS.md](CREDITS.md).
