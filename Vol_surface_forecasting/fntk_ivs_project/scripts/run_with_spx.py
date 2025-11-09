import argparse
from fntk_ivs.data import load_spx_as_dataset
from fntk_ivs.train import rolling_train_predict
from fntk_ivs.ntk import TrainConfig
from fntk_ivs.evaluate import evaluate_predictions

def main():
    p = argparse.ArgumentParser(description="Run fNTK pipeline on SPX.data format")
    p.add_argument("--spx", type=str, required=True, help="Path to SPX.data (CSV with columns incl. Date, IV, Maturity, PC_flag, Moneyness_M)")
    p.add_argument("--width", type=int, default=512)
    p.add_argument("--depth", type=int, default=3)
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--batch_size", type=int, default=128)
    p.add_argument("--horizons", type=int, nargs="+", default=[1,5,10])
    p.add_argument("--window_train", type=int, default=600, help="Rolling training window length (days)")
    p.add_argument("--window_val", type=int, default=100, help="Validation tail of each window (days)")
    p.add_argument("--device", type=str, default="cpu")
    args = p.parse_args()

    print("Loading SPX dataset...")
    ds = load_spx_as_dataset(args.spx)

    print(f"Found {len(ds.days)} business days with {len(ds.call_coeffs)} call surfaces and {len(ds.put_coeffs)} put surfaces.")

    for h in args.horizons:
        print(f"\n=== Horizon h={h} days ===")
        cfg = TrainConfig(lr=1e-3, weight_decay=1e-5, epochs=args.epochs,
                          batch_size=args.batch_size, width=args.width, depth=args.depth, device=args.device)

        preds_call = rolling_train_predict(ds.days, ds.call_coeffs, horizon=h,
                                           window_train=args.window_train, window_val=args.window_val, cfg=cfg)
        rmse_call, r2_call, n_call = evaluate_predictions(ds.days, preds_call, ds.call_points, ds.basis)
        print(f"CALL  : RMSE={rmse_call:.5f}  OoR2={r2_call:.4f}  (N={n_call})")

        preds_put = rolling_train_predict(ds.days, ds.put_coeffs, horizon=h,
                                          window_train=args.window_train, window_val=args.window_val, cfg=cfg)
        rmse_put, r2_put, n_put = evaluate_predictions(ds.days, preds_put, ds.put_points, ds.basis)
        print(f"PUT   : RMSE={rmse_put:.5f}  OoR2={r2_put:.4f}  (N={n_put})")

if __name__ == "__main__":
    main()
