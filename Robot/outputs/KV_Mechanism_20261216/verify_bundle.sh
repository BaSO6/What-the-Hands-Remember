set -eu
d="$(mktemp -d "$PWD/.audit.XXXXXXXX")"
export VE="$PWD/../../work/action_sim/.venv/bin/python"
export VP="$PWD/../GUI_Zenith/records/zenith_20261216/.venv/bin/python"
export ORIGINAL="$PWD"
unzip -qq KV_Mechanism_Evidence.zip -d "$d"
(cd "$d"
 shasum -a 256 -c CONTENT.sha256 >/dev/null
 cd KV_Mechanism_20261216
 for manifest in plan.sha256 locked.sha256 dose.sha256;do shasum -a 256 -c "$manifest" >/dev/null;done
 for name in branch verify_old audit summarize dose_summary check_groups;do "$VE" src/$name.py >/dev/null;done
 for f in results/exit.json results/verify_old.json results/audit.json results/pairs.json results/quant.json results/dose.json results/group_checks.json;do cmp "$f" "$ORIGINAL/$f";done
 "$VP" src/figures.py
 "$VP" src/main_figure.py
 for f in branches.png scenes_panel.png mechanisms.png;do cmp "$f" "$ORIGINAL/$f";done
 echo "Independent extraction and recomputation OK.")
rm -r "$d"
