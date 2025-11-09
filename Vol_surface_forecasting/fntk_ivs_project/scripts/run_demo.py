import argparse
from fntk_ivs.data import generate_synthetic_surfaces
from fntk_ivs.train import rolling_train_predict
from fntk_ivs.ntk import TrainConfig
from fntk_ivs.evaluate import evaluate_predictions

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--days", type=int, default=280)
    p.add_argument("--width", type=int, default=256)
    p.add_argument("--depth", type=int, default=3)
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--batch_size", type=int, default=128)
    p.add_argument("--horizons", type=int, nargs="+", default=[1,5])
    args = p.parse_args()

    print("Generating synthetic dataset...")
    ds = generate_synthetic_surfaces(n_days=args.days, seed=42)

    results = {}
    for h in args.horizons:
        print(f"\n=== Horizon h={h} days ===")
        cfg = TrainConfig(lr=1e-3, weight_decay=1e-5, epochs=args.epochs,
                          batch_size=args.batch_size, width=args.width, depth=args.depth, device="cpu")

        preds_call = rolling_train_predict(ds.days, ds.call_coeffs, horizon=h,
                                           window_train=200, window_val=40, cfg=cfg)
        rmse_call, r2_call, n_call = evaluate_predictions(ds.days, preds_call, ds.call_points, ds.basis)
        print(f"CALL  : RMSE={rmse_call:.5f}  OoR2={r2_call:.4f}  (N={n_call})")

        preds_put = rolling_train_predict(ds.days, ds.put_coeffs, horizon=h,
                                          window_train=200, window_val=40, cfg=cfg)
        rmse_put, r2_put, n_put = evaluate_predictions(ds.days, preds_put, ds.put_points, ds.basis)
        print(f"PUT   : RMSE={rmse_put:.5f}  OoR2={r2_put:.4f}  (N={n_put})")

        results[h] = dict(call=dict(rmse=rmse_call, r2=r2_call, N=n_call),
                          put =dict(rmse=rmse_put,  r2=r2_put,  N=n_put))

    print("\nSummary:")
    for h, res in results.items():
        print(f"h={h}:  CALL RMSE={res['call']['rmse']:.5f} R2={res['call']['r2']:.4f} | "
              f"PUT RMSE={res['put']['rmse']:.5f} R2={res['put']['r2']:.4f}")

if __name__ == '__main__':
    main()
