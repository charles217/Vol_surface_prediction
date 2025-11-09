def reconstruct_surface_from_coeffs(wpca, coeffs_forecast, grid_shape):
    flat = wpca.inverse_transform(coeffs_forecast.reshape(1, -1))[0]  # (G,)
    return flat.reshape(grid_shape)                                    # (Nx, Nm)
