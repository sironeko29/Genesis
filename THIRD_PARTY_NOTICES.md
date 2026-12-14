# Third-party notices

The repository's [MIT license](LICENSE) applies to original GENESIS source and documentation. The following works have their own terms.

## Files included in this distribution

- **Genesis UI Regular and Bold** are modified subsets of [Noto Sans CJK JP](https://github.com/notofonts/noto-cjk). © 2014–2021 Adobe. The source distribution also credits Google Corporation, 2010–2012. The fonts were subset for Japanese interface text, renamed and encoded as WOFF. Both files remain under the [SIL Open Font License 1.1](genesis/static/fonts/OFL.txt). Preserve that notice when redistributing them.
- **[unslop](https://github.com/heydamir/unslop/tree/8091f22aaf303843caf45528541f746b4767e3de)** by **Damir Sokolovsky ([@heydamir](https://x.com/heydamir))** informed the V0.3.1 interface audit. The methodology was applied to GENESIS and summarized in Japanese. The upstream skill, examples and audit working files are not included. Attribution and the [CC BY 4.0 license text](licenses/CC-BY-4.0.txt) are retained. See the [license summary](https://creativecommons.org/licenses/by/4.0/). No endorsement is implied.

## Dependencies installed separately

The source archive contains no Python runtime, dependency wheels, Chromium binaries or pretrained models. This inventory describes one tested Linux CPU installation. Consult the actual distribution's license files for each platform and version, especially when bundling binaries.

| Package | Version inspected | License of the inspected package |
| --- | --- | --- |
| [PyTorch](https://github.com/pytorch/pytorch/blob/main/LICENSE) | 2.15.0+cpu | BSD-style core. The wheel declares Apache-2.0, Apache-2.0 with LLVM exception, BSD-2-Clause, BSD-3-Clause, BSL-1.0, ISC, MIT and Zlib components |
| [NumPy](https://github.com/numpy/numpy/blob/main/LICENSE.txt) | 2.5.5 | BSD-3-Clause, 0BSD, MIT, Zlib and CC0-1.0 in package metadata. Binary wheels also ship third-party notices |
| [Gymnasium](https://github.com/Farama-Foundation/Gymnasium/blob/main/LICENSE) | 1.4.0 | MIT |
| [Flask](https://github.com/pallets/flask/blob/main/LICENSE.txt) | 3.1.3 | BSD-3-Clause |
| [psutil](https://github.com/giampaolo/psutil/blob/master/LICENSE) | 7.2.2 | BSD-3-Clause |
| setuptools, pytest | 78.1.0, 9.2.0 | MIT |
| Playwright for Python (optional browser tests) | 1.62.0 | Apache-2.0. Downloaded browsers have their own notices |

Other installed Python dependencies include Jinja2, Werkzeug, Click, itsdangerous, MarkupSafe, blinker, cloudpickle, fsspec, NetworkX, SymPy and mpmath (BSD family), filelock, Farama-Notifications, pluggy, iniconfig and pyee (MIT), typing_extensions (PSF-2.0), greenlet (MIT and PSF-2.0), Pygments (BSD-2-Clause) and packaging (Apache-2.0 or BSD-2-Clause). SQLite is accessed through the Python standard library. CI actions run on GitHub and are not vendored.

This review covers the source distribution and installed metadata. A standalone installer embedding Python, numerical libraries or a browser would require a separate inventory and license review.
