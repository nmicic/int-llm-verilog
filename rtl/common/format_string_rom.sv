// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Nenad Mićić

`default_nettype none

// Fixed protocol syntax is not model or scratch state. Initializing this ROM
// is therefore independent of the runtime-loaded MGWI and cleared scratch
// requirements.
module format_string_rom (
    input  wire        clk,
    input  wire        read_enable,
    input  wire [6:0]  read_address,
    output logic [7:0] read_data
);

    (* ram_style = "block" *) logic [7:0] memory [0:127];
    integer i;
    initial begin
        for (i = 0; i < 128; i = i + 1)
            memory[i] = 8'd0;

        memory[0] = "L";  memory[1] = "A";  memory[2] = "N";
        memory[3] = "E";  memory[4] = " ";  memory[5] = "v";
        memory[6] = "e";  memory[7] = "r";  memory[8] = "i";
        memory[9] = "l";  memory[10] = "o"; memory[11] = "g";
        memory[12] = " "; memory[13] = "s"; memory[14] = "a";
        memory[15] = "m"; memory[16] = "p"; memory[17] = "l";
        memory[18] = "e"; memory[19] = "_"; memory[20] = "h";
        memory[21] = "a"; memory[22] = "s"; memory[23] = "h";
        memory[24] = "=";

        memory[25] = " "; memory[26] = "l"; memory[27] = "o";
        memory[28] = "g"; memory[29] = "i"; memory[30] = "t";
        memory[31] = "s"; memory[32] = "_"; memory[33] = "h";
        memory[34] = "a"; memory[35] = "s"; memory[36] = "h";
        memory[37] = "=";

        memory[38] = " "; memory[39] = "s"; memory[40] = "t";
        memory[41] = "e"; memory[42] = "p"; memory[43] = "s";
        memory[44] = "=";

        memory[45] = "S"; memory[46] = "A"; memory[47] = "M";
        memory[48] = "P"; memory[49] = "L"; memory[50] = "E";
        memory[51] = " ";

        memory[52] = "R"; memory[53] = "T"; memory[54] = "L";
        memory[55] = "_"; memory[56] = "G"; memory[57] = "A";
        memory[58] = "T"; memory[59] = "E"; memory[60] = "=";

        memory[61] = "P"; memory[62] = "A"; memory[63] = "S";
        memory[64] = "S";
        memory[65] = "F"; memory[66] = "A"; memory[67] = "I";
        memory[68] = "L";

        memory[69] = "R"; memory[70] = "T"; memory[71] = "L";
        memory[72] = "_"; memory[73] = "E"; memory[74] = "R";
        memory[75] = "R"; memory[76] = "O"; memory[77] = "R";
        memory[78] = "=";
    end

    always_ff @(posedge clk) begin
        if (read_enable)
            read_data <= memory[read_address];
    end

endmodule

`default_nettype wire
