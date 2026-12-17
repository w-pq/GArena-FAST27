def main() -> int:
    from plot_resource_budget import main as plot_resource_budget
    from plot_sensitivity_quality import main as plot_sensitivity_quality
    from plot_sensitivity_w import main as plot_sensitivity_w

    plot_resource_budget()
    plot_sensitivity_w()
    plot_sensitivity_quality()
    print("wrote resource_budget.pdf, sensitivity_w.pdf, sensitivity_quality.pdf")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
