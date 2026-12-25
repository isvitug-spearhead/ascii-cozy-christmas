# ASCII Cozy Christmas

A small, dim living room drawn entirely with text characters in your terminal. The fire crackles, a Christmas tree builds itself, and a cat sleeps on the rug.

![The room in a terminal: a fireplace, a tree that builds itself, and a sleeping cat](docs/demo.gif)

[![Open in GitHub Codespaces](https://github.com/codespaces/badge.svg)](https://codespaces.new/isvitug-spearhead/ascii-cozy-christmas?quickstart=1)

It is one Python script with no game engine and no image files. Everything you see is calculated from points, rays and light, then printed as characters such as `. : + * # @`.

![Close-up of the cat, showing the characters it is made of](docs/closeup.png)

## Run it

You need Python 3.10 or newer and a terminal that supports full color.

```bash
git clone https://github.com/isvitug-spearhead/ascii-cozy-christmas.git
cd ascii-cozy-christmas
pip install -r requirements.txt
python cozy_christmas.py
```

Press `Ctrl+C` to stop.

For a sharper picture, maximize the terminal and zoom out. The room adjusts to the window: wide windows also show an armchair and a bookshelf.

### Options

| Command | What it does |
|---|---|
| `python cozy_christmas.py --fps 6` | Lowers the frame rate, for slow connections (default 12) |
| `python cozy_christmas.py --aspect 0.45` | Sets the character shape (width / height) if the moon looks like an egg |
| `python cozy_christmas.py --save cozy.mp4` | Saves a 16-second vertical video (1080 x 1920) |
| `python cozy_christmas.py --save cozy.gif` | Saves the same scene as a GIF |

Saving a video can take a few minutes.

## Make it yours

The settings are at the top of `cozy_christmas.py`:

| Setting | Changes |
|---|---|
| `MESSAGE` | The banner text (letters A to Z, digits and `!`) |
| `CAT`, `CAT_STRIPE`, `CAT_LIGHT` | The cat's fur |
| `WALL`, `BRICK`, `RUG`, `BULBS` | Room and light colors, as red, green, blue |
| `TREE_AT`, `LIGHTS_AT`, `MESSAGE_AT` | When each part of the animation starts, in seconds |
| `RAMP` | The characters used, from dark to bright |

## How it works

Every frame goes through four steps:

1. **Room.** One ray is sent out for each character on screen to find the wall, floor or furniture behind it.
2. **Points.** Thousands of points are scattered over the tree, cat and decorations, then projected onto the same grid.
3. **Light.** Each surface color is multiplied by the light reaching it from the fire and the tree.
4. **Shade.** Brighter spots get denser characters.

In the terminal, only the characters that changed are sent again, which keeps it smooth over the internet.

## Compatibility

Tested on Linux with Python 3.10 and 3.13. It should also work on macOS and Windows 10 or newer, but that has not been tested yet. If you try it, please [open an issue](https://github.com/isvitug-spearhead/ascii-cozy-christmas/issues) and say how it went.

## Using and contributing

You are welcome to run, change and share this project under the [MIT License](LICENSE). If you copy the code or a large part of it, keep the copyright and license text with it. A link back here is appreciated.

To suggest a change:

1. For anything big, open an issue first so we can agree on the idea.
2. Fork the repository and make your change on a new branch.
3. Check that both the terminal version and `--save` still work.
4. Open a pull request that explains what changed and why. A screenshot helps.

Only submit work that you wrote or have permission to share, and credit its source.

## Credits

- Created by [isvitug-spearhead](https://github.com/isvitug-spearhead), with code written with the help of Claude by Anthropic.
- Inspired by short ASCII Christmas tree videos, including one by kinet.wave. No code from them was used.
- Built with [NumPy](https://numpy.org), [Pillow](https://python-pillow.github.io) and [imageio-ffmpeg](https://github.com/imageio/imageio-ffmpeg). They are installed separately and keep their own licenses.
