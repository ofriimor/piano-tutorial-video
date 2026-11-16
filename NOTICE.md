# Third-party components

## transkun (transcription model)
`piano_tutor/assets/transkun/` contains the transkun v2 weights converted to OpenVINO format,
and `piano_tutor/engine.py` ports its decoder to numpy.
transkun © 2021 Yujia Yan, MIT licence (`piano_tutor/assets/transkun/LICENSE`).
Paper: Yujia Yan, Zhiyao Duan, *Scoring intervals using non-hierarchical transformer for
automatic piano transcription*, ISMIR 2024. <https://github.com/Yujia-Yan/Transkun>

## Salamander Grand Piano V3 (piano sound)
`piano_tutor/assets/salamander/` contains a subset (8 of 16 velocity layers, key-release
noises), trimmed and re-encoded as Ogg Vorbis, of the Salamander Grand Piano V3
(Yamaha C5) by **Alexander Holm**, retuned version by Markus Fiedler, SFZ mapping by kinwie.
Licence: Creative Commons Attribution 3.0 (`piano_tutor/assets/salamander/LICENSE`).
Source: <https://archive.org/details/SalamanderGrandPianoV3>,
<https://github.com/sfzinstruments/SalamanderGrandPiano>
