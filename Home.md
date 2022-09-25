`mvreprobit` is an R package for estimating multivariate random-effect probit models. 

The `mvreprobit` R package contains code associated with the article

> Steele, F., Zhang, S., Grundy, E., and Burchardt, T. (2022). Longitudinal analysis of exchanges of support between parents and children in the UK.

## Why `mvreprobit`?
- Efficient. Tailored code to handle random effects sampling and sampling of correlation matrix parameters. 
- A general algorithm which can handle a group of random effect probit models and can be extended easily.
- Concise code with pure R.  


## Install the `mvreprobit` package from GitHub
```
## install required packages
required_packages <- c("remotes", "truncnorm", "mvtnorm", "MCMCpack", "matrixcalc")
new_packages <- required_packages[!(required_packages %in% installed.packages()[,"Package"])]
if(length(new_packages)) install.packages(new_packages)

remotes::install_github("slzhang-fd/mvreprobit")
```

## Usage 
Check two examples in 
- [Four-variate-one-re-probit-model](https://github.com/slzhang-fd/mvreprobit/wiki/1.-Four-processes-one-random-effects-probit-model)
- [Four-variate-three-re-probit-model](https://github.com/slzhang-fd/mvreprobit/wiki/2.-Four-processes-three-random-effects-probit-model)
