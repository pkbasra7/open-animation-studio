"""
Smoke test: build the three v3 children (body -> dress -> rig) headless, without rendering.
Needs the CC0 Human Base Meshes:  python3 scripts/fetch_assets.py --base-meshes

  blender -b --python tests/smoke_characters_v3.py
Exits with code 1 if any child fails to build.
"""
import sys
import traceback
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "pipeline" / "lookdev"))
import bpy                                    # noqa: E402

import characters_v3 as C3                    # noqa: E402
import characters_v3_dress as D               # noqa: E402
import characters_v3_rig as R                 # noqa: E402
import lib                                    # noqa: E402

failed = []
sc = lib.new_scene("SmokeV3")
bases = C3.load_bases()
for kind in ("girl", "boy", "baby"):
    try:
        coll = lib.collection(sc, f"V3_{kind}")
        r = C3.build_body(coll, kind, bases)
        D.dress(coll, kind, r)
        R.build_rig(sc, coll, kind, r)
        meshes = [o for o in coll.all_objects if o.type == "MESH"]
        arms = [o for o in coll.all_objects if o.type == "ARMATURE"]
        assert meshes and len(arms) == 1, f"{kind}: {len(meshes)} meshes, {len(arms)} armatures"
        print(f"[smoke] {kind}: OK ({len(meshes)} meshes, {len(arms[0].data.bones)} bones)")
    except Exception:
        traceback.print_exc()
        failed.append(kind)
print("[smoke] FAILED: " + ", ".join(failed) if failed else "[smoke] all v3 children built")
sys.exit(1 if failed else 0)
