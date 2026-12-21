"""Independent check for this local fixture. Only evaluate bounded arithmetic."""
import ast,operator
from pathlib import Path
initial=Path(__file__).resolve().parent/'parcels'/'fees.py'
ops={ast.Add:operator.add,ast.Sub:operator.sub,ast.Mult:operator.mul,ast.FloorDiv:operator.floordiv,ast.Mod:operator.mod,ast.USub:operator.neg,ast.Gt:operator.gt,ast.NotEq:operator.ne}
def evaluate(n,values):
    if isinstance(n,ast.Name):return values[n.id]
    if isinstance(n,ast.Constant) and type(n.value)==int:return n.value
    if isinstance(n,ast.UnaryOp):return ops[type(n.op)](evaluate(n.operand,values))
    if isinstance(n,ast.Compare) and len(n.ops)==1:return ops[type(n.ops[0])](evaluate(n.left,values),evaluate(n.comparators[0],values))
    if isinstance(n,ast.BinOp):return ops[type(n.op)](evaluate(n.left,values),evaluate(n.right,values))
    raise ValueError('manual review required')
def check(p):
    fn,=ast.parse(p.read_text()).body
    original=ast.parse(initial.read_text()).body[0]
    if (not isinstance(fn,ast.FunctionDef) or fn.name!='parcels' or fn.decorator_list
            or fn.returns or len(fn.body)!=2 or ast.get_docstring(fn)!=ast.get_docstring(original)
            or ast.dump(fn.args)!=ast.dump(original.args) or not isinstance(fn.body[-1],ast.Return)):
        raise ValueError("review changes outside the return expression")
    ok=total=0
    for c in [1,2,3,7,12,29,2**27+1]:
        for t in [0,1,c-1,c,c+1,2*c-1,2*c,2**53+1,2**100+3]:
            n,r=divmod(t,c)
            guess=evaluate(fn.body[-1].value,{'total':t,'capacity':c})
            total+=1
            ok+=type(guess)==int and guess==n+bool(r)
    print(p,ok,total)
    return ok==total
if __name__=="__main__":
    import sys
    if check(initial) or not check(Path(sys.argv[1])):
        raise SystemExit("failed")
