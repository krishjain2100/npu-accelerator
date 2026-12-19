# Presentation: NPU hardware accelerator

Slides for the COL861 course project. Open **[slides.pdf](slides.pdf)** to read the deck.

The talk has 31 numbered slides, plus two section dividers, and is planned for 22:30. Most slides reveal their content in steps, and each step is a separate PDF page, so the PDF has more pages than slides.

## Files

| File | Purpose |
|---|---|
| [slides.pdf](slides.pdf) | The deck |
| [slides.tex](slides.tex) | Beamer source for the slides |
| [content.md](content.md) | Slide text, speaker notes and the evidence behind each slide |
| [assets/](assets) | Figures used in the slides |

## Build

Install [Tectonic](https://tectonic-typesetting.github.io/) and the DejaVu Serif and DejaVu Sans Mono fonts. From the repository root:

```sh
tectonic presentation/slides.tex
```

This regenerates `slides.pdf`. Tectonic may download TeX packages on the first run.

## Edit

Edit `slides.tex`, rebuild, and keep `content.md` in step. The slides are not generated from it.
