# Common memory contract

The common core issues one 16-bit request at a time using `req_valid` and
`req_ready`. A request contains a word address, a read/write selector, write
data, and four nibble write enables. Every accepted request produces exactly
one `rsp_valid` response, which remains stable until `rsp_ready`.

Read latency and either side's backpressure are unconstrained. Requests are
completed in issue order. Write response data is undefined. A caller must not
depend on read-during-write behavior or on any location it has not explicitly
initialized.

MGWI byte `2*n` maps to word `n[7:0]`; byte `2*n+1` maps to `n[15:8]`.
`rv_mem16_model.sv` is the behavioral simulation implementation, while the
iCE40 implementation is `rtl/ice40/spram16_adapter.sv`.
