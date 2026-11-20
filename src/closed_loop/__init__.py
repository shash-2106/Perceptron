"""Perceptron closed-loop learning for real detectors (IDD-AW driving, DeepPCB).

Independent of ``src.physical_state`` (simulator track) and of the shared
campaign graph in ``src.agent.orchestration``; it reuses the existing
procedural generator, YOLO detector wrapper and detection matcher.
"""
