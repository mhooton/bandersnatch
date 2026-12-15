# Credits

bandersnatch is by Matthew Hooton, under the [BSD 3-clause licence](https://github.com/mhooton/bandersnatch/blob/main/LICENSE). It
builds on work by others.

## IDL Astronomy User's Library

The aperture photometry and sky estimation in `src/aper.py` follow `aper`, `mmm`,
`pixwt` and `meanclip` from the
[IDL Astronomy User's Library](https://github.com/wlandsman/IDLAstro), maintained
by Wayne Landsman. `aper` and `mmm` were adapted there from DAOPHOT, and `pixwt`
from a routine by Marc Buie. The library's licence applies to that work:

```
Copyright (c) 2014, Wayne Landsman

Redistribution and use in source and binary forms, with or without
modification, are permitted provided that the following conditions are
met:

    Redistributions of source code must retain the above copyright
    notice, this list of conditions and the following disclaimer.

    Redistributions in binary form must reproduce the above copyright
    notice, this list of conditions and the following disclaimer in
    the documentation and/or other materials provided with the
    distribution.

THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS
"AS IS" AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT
LIMITED TO, THE IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR
A PARTICULAR PURPOSE ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT
HOLDER OR CONTRIBUTORS BE LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL,
SPECIAL, EXEMPLARY, OR CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT
LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES; LOSS OF USE,
DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON ANY
THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT
(INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
```

## NGTS and SPECULOOS pipelines

`src/create_lists.py` began as `createlists.py`, written for the
[NGTS zero-level pipeline](https://github.com/NGTS/zlp-script) by Philipp
Eigmüller in February 2014, with later changes by Simon Walker. It reached
bandersnatch by way of the SPECULOOS pipeline and has since been rewritten. Thanks
to the authors of both.
