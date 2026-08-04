# Interactive Facial Point Cloud

A real-time interactive visual system that connects a Python MediaPipe face tracker to a Processing generative point-cloud renderer through OSC and shared video frames.

## Motivation

This project explores interactive workflow orchestration between computer vision, live camera input, and generative visual output. The goal is not only to render a facial effect, but to design a system where tracking, transport, rendering, and live control remain independent enough to evolve separately.

The project was developed through AI-assisted natural-language engineering. Prompts were used to reason about camera ownership, OSC packet structure, live parameter control, the split between Python and Processing, and the interaction model of a fixed control menu driving a live visual system.

## Philosophy

The system follows an L-shaped architecture: one side captures and interprets the physical world, while the other side transforms that data into a controllable visual grammar.

Python owns the camera and tracking pipeline. Processing owns visual synthesis and interaction. OSC connects the two layers, while a shared JPEG frame provides a robust video handoff without requiring both runtimes to open the camera.

## Development Methodology

The project was shaped through iterative prompt engineering and conversational debugging. Natural-language reasoning directly influenced:

- the decision to make Python the single owner of the physical camera;
- the shared-frame strategy using atomic writes;
- the OSC namespace design for detection, mesh, pose, and expression data;
- the split between face and background point-cloud layers;
- the fixed menu architecture for live parameter changes;
- the body-grammar abstraction that compiles tracking signals into visual modifiers.

## Architecture Overview

The project has two coordinated runtimes.

Python tracking bridge:

- `tracking_python/Main.py` opens the webcam, runs MediaPipe Face Landmarker, smooths selected signals, sends OSC messages, and writes the current camera frame to `frame_share/latest.jpg`.
- `tracking_python/models/face_landmarker.task` is the MediaPipe model used by the tracker.
- `verificar_entorno.py`, `.bat`, and `.sh` help check the runtime environment.

Processing visual renderer:

- `CanvasDualFacial/CanvasDualFacial.pde` receives OSC data, reads the shared camera frame, renders the live point-cloud composition, manages sliders, captures frames, and records short image sequences.
- `MeshFaces.pde` and `Topology.pde` provide mesh topology used for face masks and landmark relationships.
- `CanonicalMesh.pde` stores canonical mesh data for face-related structure.

## Technical Implementation

The Python process uses OpenCV and MediaPipe to detect a face, extract 468 base landmarks, read blendshape scores, derive head pose, smooth selected signals, and send normalized data over OSC to `127.0.0.1:9005`.

The Processing sketch listens for `/face/mesh` and `/face/detected`, enlarges the OSC datagram buffer to handle the landmark payload, and uses the live mesh as a spatial anchor. It draws two always-available point-cloud layers:

- face layer: clipped to the real face silhouette using projected mesh triangles;
- background layer: covers the full live panel and samples camera colors.

The renderer modulates density, scale, turbulence, opacity, motion trails, color palettes, contrast, and video blending. A body-state and grammar layer compiles movement, presence, stillness, scale, and depth into numeric modifiers that influence the final visual behavior.

## How It Works

1. Run the Python tracker.
2. Python opens the camera, detects the face, and writes `frame_share/latest.jpg`.
3. Python sends OSC messages containing detection state and mesh landmarks.
4. Processing reads the shared frame and listens for OSC.
5. Processing builds a live face mask from the mesh topology.
6. The renderer samples camera pixels into point-cloud cells and applies depth, motion, and grammar modifiers.
7. The menu controls parameters in real time and can capture stills or short sequences.

## Installation

Install Processing 4 and Python 3.10+.

Python dependencies:

```bash
pip install opencv-python mediapipe numpy python-osc
```

Processing dependencies:

- `oscP5`
- `netP5`

Install both from Processing's Contribution Manager.

## Usage

From `tracking_python/`, start the tracker:

```bash
python Main.py
```

Then open and run `CanvasDualFacial/CanvasDualFacial.pde` in Processing.

Controls:

- Use the right-side menu to change grammar mode, color mode, active region, and sliders.
- `E`: generate a curated emergent preset
- `S`: capture a still image
- `R`: record a short image sequence

Output captures are written to `capturas/`.

## Project Structure

```text
interactive-facial-point-cloud/
  tracking_python/
    Main.py                    # Camera, MediaPipe tracking, OSC, shared frame writer
    verificar_entorno.py       # Environment check helper
    verificar_entorno.bat      # Windows environment check
    verificar_entorno.sh       # Shell environment check
    models/
      face_landmarker.task     # MediaPipe model asset
  CanvasDualFacial/
    CanvasDualFacial.pde       # Processing renderer, UI, OSC receiver, capture tools
    MeshFaces.pde              # Face mesh triangle topology
    Topology.pde               # Mesh topology support
    CanonicalMesh.pde          # Canonical mesh data
```

## Future Work

- Add a `requirements.txt`.
- Add screenshots and short demo clips.
- Document OSC messages in `docs/osc-protocol.md`.
- Add MIDI or controller mapping using the existing normalized slider interface.
- Consider replacing JPEG handoff with a local video transport if lower latency becomes necessary.
- Add configuration files for camera index, resolution, and OSC port.

## License

Add a license before publishing. Also document the license and redistribution terms for the bundled MediaPipe model asset.

