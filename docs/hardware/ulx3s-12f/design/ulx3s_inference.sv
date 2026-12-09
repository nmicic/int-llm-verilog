`default_nettype none
module ulx3s_inference (
    input wire clk_25mhz,
    input wire uart_rx,
    output wire uart_tx,
    output wire status_busy,
    output wire status_error
);
    // The JTAG chain and UART share the FTDI. Hold reset at power-up until
    // the host has opened the UART and completed a BREAK. Another BREAK
    // starts a fresh model/load session without reconfiguring the FPGA.
    logic [1:0] rx_sync = 2'b11;
    logic [15:0] low_cycles = 16'd0;
    logic break_detected = 1'b0;
    logic running = 1'b0;
    always_ff @(posedge clk_25mhz) begin
        rx_sync <= {rx_sync[0], uart_rx};
        if (!rx_sync[1]) begin
            if (low_cycles != 16'hffff)
                low_cycles <= low_cycles + 16'd1;
            if (low_cycles == 16'd49999) begin
                running <= 1'b0;
                break_detected <= 1'b1;
            end
        end else begin
            low_cycles <= 16'd0;
            if (break_detected) begin
                running <= 1'b1;
                break_detected <= 1'b0;
            end
        end
    end
    ecp5_top inference (
        .clk_25mhz(clk_25mhz), .reset_n(running),
        .uart_rx(uart_rx), .uart_tx(uart_tx),
        .status_busy(status_busy), .status_error(status_error)
    );
endmodule
`default_nettype wire
