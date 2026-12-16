# Source inside the container (bench/bench.slurm, bench/iiwa.slurm) to render MuJoCo on the CPU:
#   . /workspace/run/bench/cpu_gl.sh
# Installs Mesa's software OpenGL (llvmpipe through OSMesa) once into /workspace/bench/mesa
# (= /scratch/$USER/hjepa_work/bench/mesa) with micromamba, then points MuJoCo at it. Mesa is pinned
# below 25.1, the release that dropped OSMesa. Needs the network the first time (compute nodes have it).
MESA=/workspace/bench/mesa
if ! ls $MESA/env/lib/libOSMesa.so.* >/dev/null 2>&1; then
  echo "cpu_gl: installing Mesa (software OpenGL) into $MESA"
  tmp=$MESA.tmp.$$; rm -rf $tmp; mkdir -p $tmp
  python - $tmp <<'EOF' || { echo "cpu_gl: micromamba download failed" >&2; exit 1; }
import io, sys, tarfile, urllib.request
data = urllib.request.urlopen("https://micro.mamba.pm/api/micromamba/linux-64/latest", timeout=120).read()
with tarfile.open(fileobj=io.BytesIO(data), mode="r:bz2") as t:
    t.extract("bin/micromamba", sys.argv[1], filter="data")
EOF
  MAMBA_ROOT_PREFIX=$tmp/root $tmp/bin/micromamba create -y -q -p $tmp/env -c conda-forge "mesalib<25.1" >/dev/null \
    || { echo "cpu_gl: Mesa install failed" >&2; exit 1; }
  rm -rf $tmp/root
  if ls $MESA/env/lib/libOSMesa.so.* >/dev/null 2>&1; then rm -rf $tmp; else rm -rf $MESA; mv $tmp $MESA; fi  # another job may have finished first
fi
export OSMESA_LIB=$(ls $MESA/env/lib/libOSMesa.so.* | sort | head -1)
export MUJOCO_GL=osmesa PYOPENGL_PLATFORM=osmesa GALLIUM_DRIVER=llvmpipe LP_NUM_THREADS=${LP_NUM_THREADS:-1}
export PYTHONPATH=/workspace/run/bench/cpu_gl${PYTHONPATH:+:$PYTHONPATH}
python - <<'PYEOF' || { echo "cpu_gl: CPU rendering does not work (see above)" >&2; exit 1; }
import mujoco
m = mujoco.MjModel.from_xml_string('<mujoco><worldbody><light pos="0 0 1"/>'
                                   '<geom type="sphere" size=".2" rgba="1 0 0 1"/></worldbody></mujoco>')
d = mujoco.MjData(m); mujoco.mj_forward(m, d)
r = mujoco.Renderer(m, 64, 64); r.update_scene(d); img = r.render()
assert img[..., 0].max() > 50, "test frame is blank"
print("cpu_gl: test frame drawn on the CPU")
PYEOF
echo "cpu_gl: MuJoCo renders on the CPU with $OSMESA_LIB"
