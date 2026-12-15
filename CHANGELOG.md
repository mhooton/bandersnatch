# Changelog

## 0.1.0

15 December 2026

The first release, and the first under the name quoits. Until now it was called
bandersnatch and run from a copy of the repository.

- Installs with `pip install quoits`, and everything is run with one command, `quoits`.
- Camera files for the Isaac Newton Telescope's Wide Field Camera, the Las Cumbres
  Observatory 1 m telescopes and two SPECULOOS cameras are included. They are used by
  name, with nothing to copy.
- `quoits example` makes a synthetic night to practise on.

For anyone who used it as bandersnatch, these change results:

- Star positions typed with decimals no longer shift every aperture by the decimal part.
- A run that needs the barycentric correction but has no coordinates for the target now
  stops. It used to record times that could be wrong by up to 8.3 minutes.
- Repeating only the photometry now measures calibrated images. After a normal run it
  used to measure the raw ones.
- The predicted scintillation noise now falls with telescope diameter instead of rising.

[Coming from bandersnatch](https://quoits.readthedocs.io/en/latest/troubleshooting.html#coming-from-bandersnatch)
has the practical details.
