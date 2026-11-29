"""Rebuild the offline timebase handoff for the ten observed heats."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from align_q0 import CONFIG, align_all, p0_clock_with_audit
from io_q0 import verified_heats
from templates_q0 import build, pool


def jsonable(value):
    import numpy as np
    if isinstance(value,dict):
        return {str(k):jsonable(v) for k,v in value.items()}
    if isinstance(value,(list,tuple,np.ndarray)):
        return [jsonable(v) for v in value]
    if isinstance(value,(float,np.floating)):
        return float(value) if np.isfinite(value) else None
    if isinstance(value,np.integer):
        return int(value)
    if isinstance(value,np.bool_):
        return bool(value)
    return value


def dump(path,data):
    path.write_text(json.dumps(jsonable(data),allow_nan=False,separators=(",",":")),encoding="utf-8")


def main():
    heats, _, _ = verified_heats()
    actual = {}
    for h in heats.values():
        tpl = build(heats, pool(heats, h.id, h.group, "all"))
        fits, _ = align_all(h.raw, tpl)
        p0, clock = p0_clock_with_audit(h.raw)
        actual[h.id] = dict(
            **h.meta, training_ids=tpl.train, phase_axis=tpl.phase,
            duration_source=tpl.duration, template_duration_s=tpl.t[-1], config=CONFIG,
            operational=None if p0.status.startswith("unresolved") else "P0_IVS_Clock",
            operational_duration_source="within_heat_local_tick_envelope",
            p0_status=p0.status, p0_lo=clock.bracket_time("lo"), p0_hi=clock.bracket_time("hi"),
            paths={name: fit.path for name, fit in fits.items()},
            statuses={name: fit.status for name, fit in fits.items()},
        )
    results = Path(__file__).resolve().parents[1] / "results"
    results.mkdir(exist_ok=True)
    with TemporaryDirectory(dir=results) as stage:
        output = Path(stage) / "q0_timebase_handoff.json"
        dump(output, dict(
            offline_only=True,
            q3_online_prohibition="Q3 online inference must not consume Q0 paths, full-heat scales, endpoints or two-sided clocks.",
            segment_provenance="Q1 oxygen and gas break map checked by Q2 extract_segments; all paths restricted to seg0.",
            p0_brackets="Conditional jump-envelope sensitivity; not confidence intervals.",
            heats=actual,
        ))
        output.replace(results / output.name)


if __name__ == "__main__":
    main()
