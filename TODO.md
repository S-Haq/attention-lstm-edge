# TODO: Calculate Model Category (Completed)

1. [x] Gather hyperparameters from code (d_h=64, m=10, B=32, η=0.001, Optimizer=Adam, K=1)
2. [x] Read sample data for n (feature count = 3)
3. [x] Instantiate model with defaults and count parameters (~33,856 trainable params; manual LSTM calc: 2 layers ~34k total)
4. [x] Calculate category: **TinyML/Edge-Suitable** (small param count <50k, seq=10 low memory/FLOPs, optimized for edge inference)
5. [x] Output final table/result and complete
