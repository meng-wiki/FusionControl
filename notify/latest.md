# S1 部署包：PSM 逆映射并入 rescale

- 分支 deploy/s1-it1080-mpc-format，提交 c0ebe5f099bb32935e23a03495fdc171a5d5a7da
- https://github.com/meng-wiki/FusionControl/commit/c0ebe5f099bb32935e23a03495fdc171a5d5a7da
- 删除 psm_inverse_v4_pair.npz 和 psm_inverse 算子；PSM 逆映射系数作为常量并入 rescale 的 min/max，平台正向 PSM 照常开启
- FGE 400–500 ms 跑满 100 步，无报错；codeup 未改
