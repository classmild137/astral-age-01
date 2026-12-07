#!/usr/bin/env python3
"""Astral Age Sprint entrypoint (program/v1, standard library only).

Copies keyframes.jpg - the 8-still sheet of video.mp4, made with the kit's
exact ffmpeg commands - to /output/entry.png and prints that path.
"""
import os
import shutil

HERE = os.path.dirname(os.path.abspath(__file__))
# The harness reads MAKEFUN_OUTPUT_DIR; default is /output.
OUT = os.path.join(os.environ.get("MAKEFUN_OUTPUT_DIR", "/output"), "entry.png")

shutil.copyfile(os.path.join(HERE, "keyframes.jpg"), OUT)
print(OUT)
