        X, y, test_size=args.test_size, random_state=args.random_state,
        stratify=y,
    )
    train_gender = X_train[SENSITIVE].reset_index(drop=True)
    test_gender = X_test[SENSITIVE].reset_index(drop=True)
    X_train = X_train.reset_index(drop=True)
    X_test = X_test.reset_index(drop=True)
    y_train = y_train.reset_index(drop=True)
    y_test = y_test.reset_index(drop=True)

    lr = LogisticRegression(max_iter=2000, random_state=args.random_state)
    rf = RandomForestClassifier(
        n_estimators=300, min_samples_leaf=3, random_state=args.random_state,
        n_jobs=-1,
    )

    experiments = [
        ("Logistic Regression - with gender", make_pipeline(lr, True), True, False),
        ("Random Forest - with gender", make_pipeline(rf, True), True, False),
        ("Logistic Regression - without gender", make_pipeline(
            LogisticRegression(max_iter=2000, random_state=args.random_state), False
        ), False, False),
        ("Logistic Regression - reweighed", make_pipeline(
            LogisticRegression(max_iter=2000, random_state=args.random_state), True
        ), True, True),
        ("Random Forest - reweighed", make_pipeline(
            RandomForestClassifier(n_estimators=300, min_samples_leaf=3,
                                   random_state=args.random_state, n_jobs=-1), True
        ), True, True),
    ]

    performance_rows, fairness_rows, group_tables = [], [], []
    for name, pipeline, include_gender, reweigh in experiments:
        train_features = X_train if include_gender else X_train.drop(columns=[SENSITIVE])
        test_features = X_test if include_gender else X_test.drop(columns=[SENSITIVE])

        # Inner validation split: select a decision threshold without touching test data.
        sub_idx, val_idx = train_test_split(
            np.arange(len(y_train)), test_size=0.20,
            random_state=args.random_state, stratify=y_train,
        )
        X_sub, X_val = train_features.iloc[sub_idx], train_features.iloc[val_idx]
        y_sub, y_val = y_train.iloc[sub_idx], y_train.iloc[val_idx]

        validation_pipeline = make_pipeline(
            LogisticRegression(max_iter=2000, random_state=args.random_state)
            if "Logistic Regression" in name else
            RandomForestClassifier(n_estimators=300, min_samples_leaf=3,
                                   random_state=args.random_state, n_jobs=-1),
            include_gender,
        )
        validation_kwargs = {}
        if reweigh:
            sub_sensitive = train_gender.iloc[sub_idx].reset_index(drop=True)
            sub_labels = y_sub.reset_index(drop=True)
            validation_kwargs["model__sample_weight"] = calculate_reweighing_weights(
                pd.concat([sub_sensitive.rename(SENSITIVE), sub_labels.rename(TARGET)], axis=1)
            )
        validation_pipeline.fit(X_sub, y_sub, **validation_kwargs)
        validation_probabilities = validation_pipeline.predict_proba(X_val)[:, 1]
        threshold = choose_f1_threshold(y_val, validation_probabilities)

        # Refit the final model on all training rows; test rows remain untouched.
        final_fit_kwargs = {}
        if reweigh:
            final_fit_kwargs["model__sample_weight"] = calculate_reweighing_weights(
                pd.concat([train_gender.rename(SENSITIVE), y_train.rename(TARGET)], axis=1)
            )
        pipeline.fit(train_features, y_train, **final_fit_kwargs)
        metrics, group_table, fairness, predictions = evaluate_model(
            name, pipeline, test_features, y_test, test_gender, threshold
        )
        performance_rows.append(metrics)
        fairness_rows.append({"model": name, **fairness})
        group_table = group_table.reset_index()
        group_table.insert(0, "model", name)
        group_tables.append(group_table)

        print(f"\n{'=' * 68}\n{name}\n{'=' * 68}")
        print("Performance:")
        for key, value in metrics.items():
            if key != "model":
                print(f"  {key}: {value:.4f}")
        print("\nGroup metrics:")
        print(group_table.to_string(index=False))
        print("\nFairness differences (group 2 minus group 1):")
        for key, value in fairness.items():
            print(f"  {key}: {value:.4f}" if isinstance(value, (float, np.floating)) and np.isfinite(value) else f"  {key}: {value}")

    performance_df = pd.DataFrame(performance_rows)
    fairness_df = pd.DataFrame(fairness_rows)
    group_df = pd.concat(group_tables, ignore_index=True)

    performance_df.to_csv(output_dir / "model_performance.csv", index=False)
    fairness_df.to_csv(output_dir / "fairness_summary.csv", index=False)
    group_df.to_csv(output_dir / "group_metrics.csv", index=False)

    # One plot for predictive performance.
    ax = performance_df.set_index("model")["accuracy"].plot(
        kind="bar", figsize=(11, 5), ylim=(0, 1), title="Test-set accuracy comparison"
    )
    ax.set_ylabel("Accuracy")
    ax.set_xlabel("")
    plt.xticks(rotation=25, ha="right")
    plt.tight_layout()
    plt.savefig(output_dir / "accuracy_comparison.png", dpi=160)
    plt.close()

    # One plot for predicted selection rates by gender.
    pivot = group_df.pivot(index="model", columns="gender", values="predicted_selection_rate")
    ax = pivot.plot(kind="bar", figsize=(11, 5), ylim=(0, 1),
                    title="Predicted selection rate by gender (test set)")
    ax.set_ylabel("Predicted selection rate")
    ax.set_xlabel("")
    plt.xticks(rotation=25, ha="right")
    plt.tight_layout()
    plt.savefig(output_dir / "group_selection_rates.png", dpi=160)
    plt.close()

    print(f"\nDONE. Results saved in: {output_dir.resolve()}")
    print("Files: model_performance.csv, fairness_summary.csv, group_metrics.csv,")
    print("       accuracy_comparison.png, group_selection_rates.png")
    print("\nResearch note: these metrics compare predictions against historical labels;")
    print("they do not establish whether the historical hiring decisions were fair.")


if __name__ == "__main__":
    main()