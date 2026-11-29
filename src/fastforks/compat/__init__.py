"""Drop-in entry points of other projects, backed by fastforks models.

`fastforks.compat.rembg` mirrors `rembg` (`remove`, `new_session`), `fastforks.compat.controlnet_aux` mirrors the
`controlnet_aux` processor classes (`HEDdetector`, `MidasDetector`, `DWposeDetector`, ...). Change the import line,
keep the calls; the models are the fastforks ones (same or a named replacement network, see each module's tables).
Neither project is imported or required.
"""
