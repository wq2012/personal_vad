"""Setup script for the Personal VAD (personal_vad) package."""

import setuptools

with open("README.md", "r", encoding="utf-8") as fh:
  LONG_DESCRIPTION = fh.read()

with open("requirements.txt", "r", encoding="utf-8") as fin:
  DEPENDENCIES = [
      line.strip()
      for line in fin
      if line.strip() and not line.strip().startswith("#")
  ]

setuptools.setup(
    name="personal-vad",
    version="0.2.2",
    author="Quan Wang, Shaojin Ding, Ignacio Lopez Moreno",
    author_email="quanw@google.com",
    description=(
        "Personal VAD: Speaker-Conditioned Target Voice Activity Detection"
    ),
    long_description=LONG_DESCRIPTION,
    long_description_content_type="text/markdown",
    url="https://github.com/wq2012/personal_vad",
    packages=setuptools.find_packages(
        include=["personal_vad", "personal_vad.*"]
    ),
    install_requires=DEPENDENCIES,
    entry_points={
        "console_scripts": [
            "pvad-download-mls=personal_vad.cli.download_mls:main",
            "pvad-prepare-dataset=personal_vad.cli.prepare_dataset:main",
            "pvad-train=personal_vad.cli.train:main",
            "pvad-evaluate=personal_vad.cli.evaluate:main",
            "pvad-export-tflite=personal_vad.cli.export_tflite:main",
            "pvad-inference=personal_vad.cli.inference:main",
            "pvad-run-benchmarks=personal_vad.cli.run_benchmarks:main",
        ],
    },
    classifiers=[
        "Programming Language :: Python :: 3",
        "License :: OSI Approved :: Apache Software License",
        "Operating System :: OS Independent",
        "Topic :: Multimedia :: Sound/Audio :: Speech",
        "Topic :: Scientific/Engineering :: Artificial Intelligence",
    ],
    python_requires=">=3.9",
)
