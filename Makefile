.PHONY: setup lint type test check demo media readme

setup:
	uv sync --all-groups

lint:
	uv run ruff check .
	uv run ruff format --check .

type:
	uv run mypy src

test:
	uv run pytest -n 4 --dist worksteal --cov=lineguard --cov-report=term-missing --cov-fail-under=85

check: lint type test

# Generated parts, model bundle, annotated video. Downloads ImageNet weights once.
demo: data/synthetic/synthetic_disc artifacts/bundles/synthetic/bundle.json
	uv run lineguard demo --bundle artifacts/bundles/synthetic --out artifacts/demo.mp4

data/synthetic/synthetic_disc:
	uv run lineguard gen-data --out data/synthetic

artifacts/bundles/synthetic/bundle.json: | data/synthetic/synthetic_disc
	uv run lineguard build --data data/synthetic --category synthetic_disc --out artifacts/bundles/synthetic

# README.md from tools/readme.template.md and the numbers in docs/reports.
readme:
	uv run python tools/readme.py

# The committed GIF. Needs ffmpeg.
media: demo
	ffmpeg -v error -y -ss 2 -t 8 -i artifacts/demo.mp4 -filter_complex \
	  "fps=10,scale=720:-1:flags=lanczos,split[a][b];[a]palettegen=max_colors=96[p];[b][p]paletteuse=dither=none" \
	  docs/media/demo.gif
