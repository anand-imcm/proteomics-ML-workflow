from engines.regression.protein_regression import _cli, train_regression_model


def neural_network_regression_nested_cv(inp, prefix=None, feature_selection_method="no", imputation="median", covariates=None, categorical_covariates=None):
    return train_regression_model(inp, prefix, "Neural_Network_reg", feature_selection_method,
                                  imputation=imputation, covariates=covariates,
                                  categorical_covariates=categorical_covariates)


if __name__ == "__main__":
    _cli("Neural_Network_reg")
