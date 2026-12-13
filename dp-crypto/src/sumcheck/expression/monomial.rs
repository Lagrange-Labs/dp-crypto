use ark_ff::PrimeField;
use itertools::{Itertools, chain, iproduct};
use serde::{Deserialize, Serialize};

use super::Expression;
use Expression::*;
use std::{fmt::Display, iter::Sum};

impl<F: PrimeField> Expression<F> {
    pub fn get_monomial_terms(&self) -> Vec<Term<Expression<F>, Expression<F>>> {
        Self::combine(self.distribute())
            .into_iter()
            // filter coeff = 0 monimial terms
            .filter(|Term { scalar, .. }| match scalar {
                // filter term with scalar != zero
                Constant(scalar) => *scalar != F::ZERO,
                _ => true,
            })
            .collect_vec()
    }

    /// The expression as a sum of monomial terms, in the order of a depth-first, left-to-right
    /// walk: `Sum(a, b)` gives `a`'s terms then `b`'s, `Product(a, b)` the products of each of
    /// `a`'s terms with each of `b`'s, `ScaledSum(x, a, b)` `b`'s terms then those of `x * a`.
    ///
    /// Iterative, with an explicit stack: an expression built by folding `+` over many terms is a
    /// chain as deep as its number of terms (e.g. thousands of claims batched in one sumcheck),
    /// which a recursive walk would overflow the stack with.
    fn distribute(&self) -> Vec<Term<Expression<F>, Expression<F>>> {
        type Terms<F> = Vec<Term<Expression<F>, Expression<F>>>;
        enum Task<'a, F: PrimeField> {
            /// Distribute this expression, pushing its terms on the results.
            Visit(&'a Expression<F>),
            /// Pop `b`'s then `a`'s terms, push `a`'s followed by `b`'s.
            Sum,
            /// Pop `b`'s then `a`'s terms, push their pairwise products.
            Product,
            /// Pop `b`'s, `a`'s then `x`'s terms, push `b`'s followed by the products of `x`'s
            /// with `a`'s.
            ScaledSum,
        }
        fn products<F: PrimeField>(left: Terms<F>, right: Terms<F>) -> Terms<F> {
            iproduct!(left, right)
                .map(|(a, b)| Term {
                    scalar: &a.scalar * &b.scalar,
                    product: chain!(&a.product, &b.product).cloned().collect(),
                })
                .collect()
        }

        fn pop<F: PrimeField>(results: &mut Vec<Terms<F>>) -> Terms<F> {
            results
                .pop()
                .expect("an operator's operands are distributed before it")
        }

        let mut tasks = vec![Task::Visit(self)];
        let mut results: Vec<Terms<F>> = vec![];
        while let Some(task) = tasks.pop() {
            match task {
                // only contribute to scalar terms
                Task::Visit(expr @ (Constant(_) | Challenge(..) | InstanceScalar(_))) => results
                    .push(vec![Term {
                        scalar: expr.clone(),
                        product: vec![],
                    }]),
                Task::Visit(expr @ (Fixed(_) | Instance(_) | WitIn(_) | StructuralWitIn(..))) => {
                    results.push(vec![Term {
                        scalar: Expression::ONE,
                        product: vec![expr.clone()],
                    }])
                }
                // Operands are pushed in reverse, so that they are distributed, and their terms
                // pushed on the results, from left to right.
                Task::Visit(Sum(a, b)) => {
                    tasks.extend([Task::Sum, Task::Visit(b), Task::Visit(a)]);
                }
                Task::Visit(Product(a, b)) => {
                    tasks.extend([Task::Product, Task::Visit(b), Task::Visit(a)]);
                }
                Task::Visit(ScaledSum(x, a, b)) => {
                    tasks.extend([
                        Task::ScaledSum,
                        Task::Visit(b),
                        Task::Visit(a),
                        Task::Visit(x),
                    ]);
                }
                Task::Sum => {
                    let b = pop(&mut results);
                    let mut a = pop(&mut results);
                    a.extend(b);
                    results.push(a);
                }
                Task::Product => {
                    let b = pop(&mut results);
                    let a = pop(&mut results);
                    results.push(products(a, b));
                }
                Task::ScaledSum => {
                    let mut b = pop(&mut results);
                    let a = pop(&mut results);
                    let x = pop(&mut results);
                    b.extend(products(x, a));
                    results.push(b);
                }
            }
        }
        let terms = pop(&mut results);
        debug_assert!(results.is_empty());
        terms
    }

    fn combine(
        mut terms: Vec<Term<Expression<F>, Expression<F>>>,
    ) -> Vec<Term<Expression<F>, Expression<F>>> {
        for Term { product, .. } in &mut terms {
            product.sort();
        }
        terms
            .into_iter()
            .map(|Term { scalar, product }| (product, scalar))
            .into_group_map()
            .into_iter()
            .map(|(product, scalar)| Term {
                scalar: scalar.into_iter().sum(),
                product,
            })
            .collect()
    }
}

impl<F: PrimeField> Sum<Term<Expression<F>, Expression<F>>> for Expression<F> {
    fn sum<I: Iterator<Item = Term<Expression<F>, Expression<F>>>>(iter: I) -> Self {
        iter.map(|term| term.scalar * term.product.into_iter().product::<Expression<_>>())
            .sum()
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Term<S, P> {
    pub scalar: S,
    pub product: Vec<P>,
}

impl<F: PrimeField> Display for Term<Expression<F>, Expression<F>> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        // join the product terms with " * "
        let product_str = self
            .product
            .iter()
            .map(|p| p.to_string())
            .collect::<Vec<_>>()
            .join(" * ");
        // format as: scalar * (a * b * c)
        write!(f, "{} * ({})", self.scalar, product_str)
    }
}

#[cfg(test)]
mod tests {
    use crate::sumcheck::expression::{Fixed as FixedS, utils::eval_by_expr_with_fixed};

    use super::*;
    use ark_ff::{AdditiveGroup, Field, UniformRand};
    use ark_std::rand::thread_rng;

    type F = ark_bn254::Fq;

    #[test]
    fn test_to_monomial_form() {
        use Expression::*;

        let eval = make_eval();

        let a = || Fixed(FixedS(0));
        let b = || Fixed(FixedS(1));
        let c = || Fixed(FixedS(2));
        let x1 = || WitIn(0);
        let x2 = || WitIn(1);
        let x3 = || WitIn(2);
        let x4 = || WitIn(3);
        let x5 = || WitIn(4);
        let x6 = || WitIn(5);
        let x7 = || WitIn(6);

        let n1 = || Constant(F::from(103u64));
        let n2 = || Constant(F::from(101u64));
        let m = || Constant(F::from(-599));
        let r = || Challenge(0, 1, F::ONE, F::ZERO);

        let test_exprs: &[Expression<F>] = &[
            a() * x1() * x2(),
            a(),
            x1(),
            n1(),
            r(),
            a() + b() + x1() + x2() + n1() + m() + r(),
            a() * x1() * n1() * r(),
            x1() * x2() * x3(),
            (x1() + x2() + a()) * b() * (x2() + x3()) + c(),
            (r() * x1() + n1() + x3()) * m() * x2(),
            (b() + x2() + m() * x3()) * (x1() + x2() + c()),
            a() * r() * x1(),
            x1() * (n1() * (x2() * x3() + x4() * x5())) + n2() * x2() * x4() + x1() * x6() * x7(),
        ];

        for factored in test_exprs {
            let monomials = factored
                .get_monomial_terms()
                .into_iter()
                .sum::<Expression<F>>();
            assert!(monomials.is_monomial_form());

            // Check that the two forms are equivalent (Schwartz-Zippel test).
            let factored = eval(factored);
            let monomials = eval(&monomials);
            assert_eq!(monomials, factored);
        }
    }

    /// The recursive definition `distribute` implements iteratively.
    fn distribute_recursive(expr: &Expression<F>) -> Vec<Term<Expression<F>, Expression<F>>> {
        let products = |left: Vec<Term<_, _>>, right: Vec<Term<_, _>>| {
            iproduct!(left, right)
                .map(
                    |(a, b): (Term<Expression<F>, Expression<F>>, Term<_, _>)| Term {
                        scalar: &a.scalar * &b.scalar,
                        product: chain!(&a.product, &b.product).cloned().collect(),
                    },
                )
                .collect_vec()
        };
        match expr {
            Constant(_) | Challenge(..) | InstanceScalar(_) => vec![Term {
                scalar: expr.clone(),
                product: vec![],
            }],
            Fixed(_) | Instance(_) | WitIn(_) | StructuralWitIn(..) => vec![Term {
                scalar: Expression::ONE,
                product: vec![expr.clone()],
            }],
            Sum(a, b) => chain!(distribute_recursive(a), distribute_recursive(b)).collect(),
            Product(a, b) => products(distribute_recursive(a), distribute_recursive(b)),
            ScaledSum(x, a, b) => chain!(
                distribute_recursive(b),
                products(distribute_recursive(x), distribute_recursive(a))
            )
            .collect(),
        }
    }

    #[test]
    fn test_distribute_matches_recursive_definition() {
        let a = || Fixed(FixedS(0));
        let b = || Fixed(FixedS(1));
        let x1 = || WitIn(0);
        let x2 = || WitIn(1);
        let x3 = || WitIn(2);
        let n1 = || Constant(F::from(103u64));
        let r = || Challenge(0, 1, F::ONE, F::ZERO);
        let scaled = |x, a, b| ScaledSum(Box::new(x), Box::new(a), Box::new(b));

        let exprs: Vec<Expression<F>> = vec![
            a(),
            x1(),
            n1(),
            a() + b() + x1() + x2() + n1() + r(),
            (x1() + x2() + a()) * b() * (x2() + x3()) + n1(),
            scaled(x1() + r(), a() * x2() + n1(), x3() * b()),
            scaled(x1(), scaled(x2(), a(), b()), x3()) * (r() + x2()),
        ];
        let show = |terms: &[Term<Expression<F>, Expression<F>>]| {
            terms.iter().map(|t| t.to_string()).collect_vec()
        };
        for expr in &exprs {
            assert_eq!(
                show(&expr.distribute()),
                show(&distribute_recursive(expr)),
                "{expr}"
            );
        }
    }

    /// A sum folded over many terms is a chain as deep as its number of terms: distributing it
    /// must not recurse that deep.
    #[test]
    fn test_distribute_deep_sum() {
        const TERMS: usize = 200_000;
        let handle = std::thread::Builder::new()
            // far too small for a recursion per term
            .stack_size(256 * 1024)
            .spawn(|| {
                let chain = (0..TERMS).fold(Expression::<F>::ZERO, |acc, i| {
                    acc + Constant(F::from(i as u64 + 1)) * WitIn((i % 1000) as u16)
                });
                let terms = chain.get_monomial_terms();
                // Dropping the chain recurses as deep as it is, as for any boxed list: not what is
                // tested here.
                std::mem::forget(chain);
                terms.len()
            })
            .unwrap();
        // one monomial per distinct witness, the zero constants filtered out
        assert_eq!(handle.join().unwrap(), 1000);
    }

    /// Create an evaluator of expressions. Fixed, witness, and challenge values are pseudo-random.
    fn make_eval() -> impl Fn(&Expression<F>) -> F {
        // Create a deterministic RNG from a seed.
        let mut rng = thread_rng();
        let fixed = vec![F::rand(&mut rng), F::rand(&mut rng), F::rand(&mut rng)];
        let witnesses = vec![
            F::rand(&mut rng),
            F::rand(&mut rng),
            F::rand(&mut rng),
            F::rand(&mut rng),
            F::rand(&mut rng),
            F::rand(&mut rng),
            F::rand(&mut rng),
        ];
        let challenges = vec![F::rand(&mut rng), F::rand(&mut rng), F::rand(&mut rng)];
        move |expr: &Expression<F>| {
            eval_by_expr_with_fixed(&fixed, &witnesses, &[], &challenges, expr)
        }
    }
}
