from pathlib import Path
data=Path('independent52.bin').read_bytes()
pos=0
rows=[]
def parse():
 global pos
 idx=len(rows);row=[];rows.append(row)
 while data[pos]!=255:
  q,x=data[pos:pos+2];pos+=2
  j=parse()
  row.extend([q,x,j])
 pos+=1
 row.append(255)
 return idx
parse()
assert pos==len(data)
Path("book.txt").write_text("".join(chr(x+65536) for row in rows for x in row), encoding='utf-8')
print(len(rows))
