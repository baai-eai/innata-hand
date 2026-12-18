# Demo clips

This directory contains two demo clips and their camera settings. To recreate the clips, extract the frame ranges below from the source videos. [Run the demo clips](../README.md#run-the-demo-clips)

| Local video | Source | Frame range (zero-based, inclusive) |
| --- | --- | --- |
| `egodex.mp4` | EgoDex test set, `test/basic_pick_place/1.mp4`, moving a phone to a box lid | 30–137 |
| `ego4d.mp4` | Ego4D clip `d035ce2e-ce51-4753-a5d9-67f506ac8328` from HInt, arranging paper cutouts | 1469–1576 |

**EgoDex.** Save the `camera/intrinsic` matrix from the matching HDF5 file as `egodex-camera.json` with the key `K`. [EgoDex files and terms](https://github.com/apple/ml-egodex#dataset-access-and-download)

**Ego4D.** The demo uses the GoPro HERO7 Silver Wide EIS-Y fisheye profile and the HInt output camera. Undistort at 1440×1080, then resize to 960×720. Save the pinhole matrix for the resized frames as `ego4d-camera.json` with the key `K`. [GoPro profile](https://github.com/gyroflow/lens_profiles/blob/886fc616c9c2c788856f54c21d451b9cb7fc4f44/GoPro/GoPro_HERO7%20Silver_Wide_EIS-Y_1080p_4by3_1920x1440-60.00fps.json) · [HInt](https://github.com/ddshan/hint) · [Ego4D access and terms](https://ego4d-data.org/docs/start-here/#ego4d-license-agreement)
