# Shared web runtime

Load the styles, React globals, then the Torad component bundle in the order
shown in [torad_kit.py](torad_kit.py). Static pages use relative links to
the same files. No CDN, installation or remote fonts are needed.

The Torad bundle, tokens and Fold art are a snapshot. The sans role prefers
locally installed Torad; the original font binaries do not have a public
redistribution license. The public snapshot therefore packages the same
variable Manrope face used in Decode Machine, with JetBrains Mono for data.
Only the font resources and fallback in the token files differ from the source.
Keep the [Manrope](torad-kit/fonts/Manrope-OFL.txt) and
[JetBrains Mono](torad-kit/fonts/JetBrainsMono-LICENSE.txt) notices with the fonts.
The [React notice](torad-kit/React-LICENSE.txt) covers the bundled React and
React DOM 19.3.1 production globals.
