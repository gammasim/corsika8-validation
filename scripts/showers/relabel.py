import sys

import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

# usage: relabel.py PATH NEW_CASE_ID OLD_CASE_ID  (rewrites case_id of rows whose case_id == OLD)
p, new, old = sys.argv[1:4]
t = pq.read_table(p)
col = t.column("case_id")
mask = pc.equal(col, old)
newcol = pc.if_else(mask, pa.scalar(new), col)
t = t.set_column(t.schema.get_field_index("case_id"), "case_id", newcol)
pq.write_table(t, p)
print(p, "relabelled", pc.sum(mask.cast("int64")).as_py(), "rows")
