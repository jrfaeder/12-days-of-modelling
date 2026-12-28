"""How much does the failing-machine comparison hang on the number of bars? Every rotor given the same number.     python bars_machine.py 18"""
import sys; sys.path.insert(0,"."); import numpy as np, two_stories as t, lab
b=int(sys.argv[1]) if len(sys.argv)>1 else 18; lab.BARS[80]={2:b,4:b,6:b}; t.lab.BARS[80]=lab.BARS[80]
t.S={b:t.g["spans"](b)}; t.S.setdefault(20,t.S[b]); t.S.setdefault(28,t.S[b])
ones={k:t.one for k in t.X}; B=t.both(); base=t.luck(1.)
for c in (False,True):
    L=t.score(base,c); D=t.score(B,c,"poisson")-L; i=np.unravel_index(D.argmax(),D.shape); O=t.score(ones,c,"poisson")-L; j=np.unravel_index(O.argmax(),O.shape)
    print(b,"bars;","exactly nine" if c else "nine or more","; log chance of the table under luck %.1f; adding failures at most %.3g times at share %.3f width %.1f; machine without double luck at most %.3g times"%(L,np.exp(D.max()),t.SHARE[i[0]],t.W[i[1]],np.exp(O.max())),flush=True)
