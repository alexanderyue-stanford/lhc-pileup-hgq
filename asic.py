import json
import re
import shutil
import subprocess
import sys
from pathlib import Path

CLOCK_NS = 5.0
ACTIVITY = 0.25
PDK = "/OpenROAD-flow-scripts/flow/platforms/nangate45"
LIB = f"{PDK}/lib/NangateOpenCellLibrary_typical.lib"
OPENROAD = "/OpenROAD-flow-scripts/tools/install/OpenROAD/bin/openroad"

STA = f"""read_lef {PDK}/lef/NangateOpenCellLibrary.tech.lef
read_lef {PDK}/lef/NangateOpenCellLibrary.macro.mod.lef
read_liberty {LIB}
read_verilog netlist.v
link_design pileup
create_clock -period {CLOCK_NS} [get_ports clk]
set_input_delay 0 -clock clk [delete_from_list [all_inputs] [get_ports clk]]
set_output_delay 0 -clock clk [all_outputs]
set_power_activity -input -activity {ACTIVITY}
report_worst_slack -max
report_power
"""


def asic(design: Path):
    src = design / "src"
    files = " ".join(str(p.relative_to(design)) for p in sorted(src.glob("**/*.v")) if "wrapper" not in p.name)
    memdir = src / "memfiles"
    has_mem = memdir.exists() and any(memdir.glob("*.mem"))
    if has_mem:
        for mf in memdir.glob("*.mem"):
            shutil.copy2(mf, design / mf.name)
        pre = f"read_verilog -defer {files}; hierarchy -check -top pileup; proc; opt; memory_map; synth -flatten -top pileup"
    else:
        pre = f"read_verilog -defer {files}; synth -flatten -top pileup"
    yosys = (
        f"{pre}; dfflibmap -liberty {LIB}; "
        f"abc -liberty {LIB} -D {CLOCK_NS * 1000}; opt_clean; "
        f"tee -q -o asic_stat.txt stat -liberty {LIB}; write_verilog -noattr netlist.v"
    )
    (design / "sta.tcl").write_text(STA)
    log = subprocess.run(
        ["docker", "run", "--rm", "-v", f"{design.resolve()}:/work", "-w", "/work", "openroad/orfs:latest", "bash", "-c",
         f"yosys -q -p '{yosys}' && {OPENROAD} -exit -no_init sta.tcl"],
        stdout=subprocess.PIPE, text=True, check=True,
    ).stdout
    total = re.search(r"^Total\s+\S+\s+\S+\s+\S+\s+(\S+)", log, re.M)
    row = {
        "design": design.name,
        "sweep": design.parent.parent.name,
        "area_um2": float(re.search(r"Chip area for module.*?:\s*([\d.]+)", (design / "asic_stat.txt").read_text()).group(1)),
        "worst_slack_ns": float(re.search(r"worst slack max (\S+)", log).group(1)),
        "power_w": float(total.group(1)),
    }
    row["energy_pj"] = row["power_w"] * CLOCK_NS * 1e-9 * 1e12
    print(row, flush=True)
    return row


if __name__ == "__main__":
    rows = [asic(Path(p)) for p in sys.argv[1:]]
    with open("results/asic.jsonl", "a") as f:
        f.writelines(json.dumps(r) + "\n" for r in rows)
