# mini-torch

A little Autograd Enginge with backprop

```mermaid
graph LR
    a((a = 2)) --> mul["* <br/> a·b = 6"]
    b((b = 3)) --> mul
    mul --> add["+ <br/> 6 + c = 7"]
    c((c = 1)) --> add
    add --> pow["** 2 <br/> loss = 49"]

    pow -. "∂loss/∂add = 2·7 = 14" .-> add
    add -. "14" .-> c
    add -. "14" .-> mul
    mul -. "14 · b = 42" .-> a
    mul -. "14 · a = 28" .-> b
```
