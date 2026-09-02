# Single isotropic Gaussian: 100 x 100 numerical result

- Image: `100 x 100` pixels; pixel samples are at integer coordinates.
- Center: `(49.5, 49.5)` pixels.
- Standard deviation: `sigma = 10` pixels.
- Amplitude: `A = 1`; black background.
- Color: `C(x,y) = A exp(-((x-cx)^2 + (y-cy)^2)/(2 sigma^2))`.
- Analytic gradient: `grad C = -(C/sigma^2) (x-cx, y-cy)`.
- Forward difference: `dx = C(x+1,y)-C(x,y)`, `dy = C(x,y+1)-C(x,y)`.

## Extrema

- Largest sampled color: `9.975031223975e-01`.
- Theoretical maximum gradient magnitude: `6.065306597126e-02` at radius `r = sigma = 10`.
- Largest sampled analytic gradient: `6.064961982837e-02` at pixel `(43, 42)`.
- Largest sampled forward-difference magnitude: `6.266311460121e-02` at pixel `(56, 56)`.

## Selected pixels

| x | y | color | grad_x | grad_y | |grad| | forward_dx | forward_dy |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 49 | 49 | 9.975031224e-01 | 4.987515612e-03 | 4.987515612e-03 | 7.053412221e-03 | 0.000000000e+00 | 0.000000000e+00 |
| 50 | 49 | 9.975031224e-01 | -4.987515612e-03 | 4.987515612e-03 | 7.053412221e-03 | -9.925321904e-03 | 0.000000000e+00 |
| 59 | 49 | 6.360360722e-01 | -6.042342686e-02 | 3.180180361e-03 | 6.050705794e-02 | -6.052683485e-02 | 0.000000000e+00 |
| 60 | 49 | 5.755092373e-01 | -6.042846992e-02 | 2.877546187e-03 | 6.049694413e-02 | -5.994841735e-02 | 0.000000000e+00 |
| 69 | 49 | 1.491951647e-01 | -2.909305711e-02 | 7.459758234e-04 | 2.910261934e-02 | -2.704449515e-02 | 0.000000000e+00 |
| 0 | 0 | 2.284017658e-11 | 1.130588741e-11 | 1.130588741e-11 | 1.598893931e-11 | 1.444221412e-11 | 1.444221412e-11 |

`gaussian_values.csv` contains all 10,000 pixels and both gradient definitions. `color_matrix.csv` is the 100 x 100 color matrix without coordinate columns.
`render_grayscale.png` is the actual white-on-black scalar rendering; the overview uses false color only to make small values and gradient signs visible.
