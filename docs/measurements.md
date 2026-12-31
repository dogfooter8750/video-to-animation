<!-- SPDX-License-Identifier: AGPL-3.0-or-later -->
<!-- SPDX-FileCopyrightText: 2026 dogfooter and contributors -->
<!-- AGPL section 7(b) attribution applies. See NOTICE. -->
English · [한국어](measurements.ko.md) · [日本語](measurements.ja.md) · [繁體中文](measurements.zh-TW.md) | [README](../README.md)

# Measured times

Times depend on the clip and the PC. Try a short range first.

The conversion times on this page were measured before the mannequin was replaced. The current mannequin is drawn more like a real person, so creating the result video takes longer. When converting a 101-frame video on a GTX 1660 SUPER, the final step of saving the FBX and drawing the result video went from 32 to 88 seconds.

## One three second clip

The same mannequin video (384 × 512, 30 fps, 90 frames) was converted once on each system, up to the finished preview.

| GPU | System | Elapsed |
| --- | --- | ---: |
| GTX 1660 SUPER 6 GiB | Windows 11 | about 5 min |
| GTX 1660 SUPER 6 GiB | Ubuntu 24.04 on WSL2 | about 5 min 34 s |
| NVIDIA L4 (native BF16) | Linux container, 2026-12-19 | 280.37 s |

The first two ran on the same PC. Windows with an RTX card and a separate Linux desktop are untested.

On one Windows PC, processing the same pose estimates with 1, 2, 4, 8 or 12 CPU threads gave identical FBX joint positions and rotations for all seven clips. Other CPUs and MKL were not tested.

## Single-person action clips

On a Windows PC with a GTX 1660 SUPER (6 GiB) while other tasks were running, converting one person in a 4 to 10 second clip (101 to 378 frames) took 8 to 33 minutes. The time follows the number of frames more than the seconds. When the person is lost in some frames or may have been swapped with someone else, the clip is tracked once more in the opposite direction as a check, which takes longer. The 33 minutes were for 6.3 seconds at 60 frames per second (378 frames), and 19 of them went into tracking it both ways.

## Fingers

Measured on a Windows PC with a GTX 1660 SUPER (6 GiB) while other tasks were running. Reading both hands of one person took 2.5 to 3.2 seconds per frame. That is about the time a frame takes without fingers, so the whole conversion takes about twice as long. PyTorch used 2.7 GiB of graphics memory for pose estimation and 3.6 GiB while reading the hands.

| Video | Left hand read | Right hand read |
| --- | ---: | ---: |
| A dance with wide arm movements (1280×720, 24 fps, 134 frames) | 87% | 80% |
| A kick in a karate uniform, then crossed arms (360×640, 24 fps, 103 frames) | 65% | 30% |

When the FBX files of both videos were loaded back into Blender, bone positions were off by 0.002 mm or less.

## Face

On the same PC, reading the expression took 0.07 seconds per frame. That is about 3% of the time for the fingers, and it does not use the graphics card.

| Video | Face read |
| --- | ---: |
| Singing and dancing with a mop, upper body (1080×1920, 24 fps, 147 frames) | 82% |
| A dance with wide arm movements (1280×720, 24 fps, 134 frames) | 80% |
| A kick in a karate uniform, then crossed arms (360×640, 24 fps, 103 frames) | 66% |

## On a Mac

On a MacBook Pro with an M3 Pro (18-core GPU, 36 GB of memory) and macOS 27.2.1, also with other tasks running, a 2 second range at 60 fps (120 frames) with one person took about 6 minutes, and a 0.5 second range (15 frames) with two people about 3 minutes. With fingers and face, a 2 second range at 24 fps (48 frames) with one person took about 5 minutes. Blender was 5.2.2.

## Three people

Converting three people in a 120-frame (4 s) 1280 × 720, 30 fps clip on the same GTX 1660 SUPER took about 20 minutes (3.5 min to find and number them, 5.3 to 5.4 min per person, and about 12 s to assemble the stage). One person from the same clip took 5.8 minutes. Intermediate files added at most about 47 MiB of disk space, and the finished job folder was about 25 MiB. One person was hidden in 53 frames and another in 65. No span looked swapped, and overlaps were only marked for review (4 spans).

## Five people

Converting five people in a 226-frame (7.5 s) 1280 × 720, 30 fps clip took about 60 minutes of compute time, split into three sessions of about 20 minutes each because the same PC was also running other tasks (9.4 min to find and number them, 9.8 to 10.4 min per person, and about 37 s to assemble the stage). The screen showed 15.7 GiB as the space needed (15.4 GiB for one person + 4 × 74 MiB), and the free space never dropped below 41.5 GiB. Numbering stayed correct to the end (20 frames of crossing checked by eye), and 4 overlap spans were marked for review.

## What the stage step corrects

Each person is converted with a camera estimate of their own (in the five person clip −4.9 to +4.3° of tilt and 0.52 to 0.96 m of height), which left some people floating up to 25 cm for about 1.2 s while crawling on the floor at the end.

- **Floating.** Every stretch where the single person conversion believes neither foot is down is compared with a line drawn through the mask bottom of the 6 frames before and after. If the mask bottom did not rise by more than 4 % of the person's height (for at least 3 frames), it was not a jump, and the lowest point of the body is lowered onto the floor (faded over 3 frames, never below the floor). A real jump keeps its height. The frames floating over 5 cm went from 35, 21, 12, 24 and 31 to 0.
- **Sliding feet.** Inside every stretch where the conversion locked a foot, the body's orientation and position are held at one value (the mean floor point seen in the video). Between locked stretches they follow a straight line, and before the first locked stretch and after the last one, the single-person conversion's own movement is used. The frames where a locked foot slid more than 1 cm went from 66, 115, 241, 137 and 93 to 0 (the worst slide went from 12.7–25.8 cm to 1 cm or less). The largest horizontal step between two frames dropped from 8.7–19.3 cm to 2.9–5.0 cm, and the shift at the edge of a locked stretch dropped from 4.4–15.6 cm to 1.2–3.8 cm.
- **The trade-off.** The distance to the floor point seen in the video grew from 0.09–0.17 m on average (0.24–0.62 m at most) to 0.11–0.28 m (0.36–1.28 m), mostly in the crawl after the last locked stretch and in the first frames. Left-right order stayed the same and near-far order agreed with the video in 96.2 % of person pairs and frames instead of 97.3 %.
- **Jumps pushed backward.** When the mask bottom rises by more than 4 % and returns to the floor line within 0.8 s, it is not treated as moving away from the camera. Instead, the position follows a straight line between the frames before and after (this removed a 0.84 m backward drift during a jump). Because the mask alone cannot tell a real jump from a dark shoe it failed to detect (in three of four stretches the shoes were on the floor), the body is not lifted.

**Limits.** Short jumps that came out lower than they really were in the single-person conversion are not fixed in this step either. The correction does not apply to movements that are already in the air when the clip starts, that have not landed when it ends, or that stay in the air longer than 0.8 s, nor to walking far toward or away from the camera. After the last locked stretch (crawling), the position can differ from the video's floor point by up to about 0.6 m. A foot judged to be on the floor without being locked still slides as originally converted (person 1, right foot, frames 103 to 150, up to 31.8 cm).
