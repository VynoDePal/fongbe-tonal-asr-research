import sys
sys.path.insert(0,"/tmp/llmsvd_e5/pkg/scripts")
import llmsvd_model as M
for u in ("nɛ1","kpan3","n1","un","gbɛ2","mi3"): print(u, "->", M.unit_text(u))
