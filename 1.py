from itertools import permutations
from pathlib import Path

import sympy as sp


R = sp.Rational
I = sp.I
u, v, t, c, h, z, w, x, y, p, q = sp.symbols("u v t c h z w x y p q", real=True)
eta = sp.symbols("eta", real=True)
identity = sp.eye(3)
results = []


def algebra(value):
    value = sp.expand(value)
    return value if value.is_polynomial() else sp.cancel(value, extension=True)


def formatted(value):
    return str(value)


def section(title, description):
    if results:
        results.append("")
    rule = "=" * 64
    results.extend((rule, title, rule))
    if description:
        results.append(description)


def record(label, value):
    results.append(f"{label} = {formatted(value)}")


def check(_reference, label, left, right=0, *, show=None, reduce=algebra, report_value=True):
    if isinstance(left, sp.MatrixBase) and right == 0:
        right = sp.zeros(*left.shape)
    difference = left - right
    error = difference.applyfunc(reduce) if isinstance(difference, sp.MatrixBase) else reduce(difference)
    unequal = any(error) if isinstance(error, sp.MatrixBase) else error != 0
    if unequal:
        raise ArithmeticError(f"{label}: difference = {formatted(error)}")
    if report_value:
        record(label, error if show is None else show)
    results.append(f"PASS | {label}")


def vec(value, n):
    return sp.Matrix([value**j for j in range(n)])


def hankel(n, moment, shift=0):
    return sp.Matrix(n, n, lambda i, j: moment(i + j + shift))


def shift_matrix(n, amount):
    return sp.Matrix(n, n, lambda i, j: sp.binomial(i, j) * (-amount)**(i-j) if i >= j else 0)


def primitive(poly, variable, lower, upper):
    integral = sp.Poly(poly, variable).integrate().as_expr()
    return sp.expand(integral.subs(variable, upper) - integral.subs(variable, lower))


def signed_moment(j, spin, point):
    return (1 - (1 - spin) * point**(j+1)) / (j+1)


def signed_integral(poly, spin, point):
    return sum(coefficient * signed_moment(j, spin, point)
               for (j,), coefficient in sp.Poly(poly, u).terms())


def column(n, shift, limit):
    return sp.Matrix([primitive((w*w-shift)**j, w, 0, limit) for j in range(n)])


def bordered(matrix, row, values):
    return matrix.row_join(values).col_join(row.row_join(sp.zeros(1)))


def replace_column(matrix, values):
    replaced = matrix.copy()
    replaced[:, 0] = values
    return replaced.det(method="domain-ge")


def three_minor(a, b, d, e, f):
    return a*d*f-a*e**2-b**2*f+2*b*d*e-d**3


def explicit_expansions():
    def leibniz(matrix):
        terms = []
        for order in permutations(range(matrix.rows)):
            inversions = sum(j > k for i, j in enumerate(order) for k in order[i+1:])
            term = (-1)**inversions * sp.prod(matrix[i, j] for i, j in enumerate(order))
            indices = tuple(j + 1 for j in order)
            results.append(f"{indices}: {sp.sstr(term)}")
            terms.append(term)
        return sp.Add(*terms)

    corner = sp.Symbol("a")
    for n in (2, 3, 4):
        section(f"A. Explicit expansions n={n}", "")
        results.append(f"Pascal matrix L(h): {formatted(shift_matrix(n, h))}")
        moments = sp.symbols(f"m0:{2*n-1}")
        block = hankel(n, moments.__getitem__)
        results.append("Hankel Leibniz terms:")
        tau = leibniz(block)
        record("tau", tau)
        check("Hankel determinant", "bare expansion", tau, block.det(method="berkowitz"), report_value=False)

        column_vars = sp.Matrix(sp.symbols(f"u0:{n}"))
        row_vars = sp.Matrix([sp.symbols(f"v0:{n}")])
        extended = bordered(block, row_vars, column_vars)
        extended[n, n] = corner
        results.append("Bordered Leibniz terms:")
        polynomial = leibniz(extended)
        record("Bordered polynomial", polynomial)
        coefficients = sp.Matrix(n, n, lambda i, j: polynomial.coeff(row_vars[i]).coeff(column_vars[j]))
        for i in range(n):
            for j in range(n):
                results.append(f"coefficient v{i} u{j}: {sp.sstr(coefficients[i, j])}")
        check("Border coefficients", "border cofactors", coefficients, -block.adjugate(method="berkowitz"), report_value=False)
        check("Bordered determinant", "direct bordered determinant", polynomial, extended.det(method="berkowitz"), report_value=False)
        application = bordered(block, row_vars, column_vars)
        check("Zero corner", "border at a=0", polynomial.subs(corner, 0), application.det(method="berkowitz"), report_value=False)


def generic_moments():
    section("B. Translated moments and endpoint derivatives",
            "Moments m0 through m6. For the endpoint derivatives, h(a)=a0^2+a1^2+a2^2.")
    endpoints = sp.symbols("a0:3", real=True)
    g0, g1 = sp.symbols("gamma0 gamma1", real=True)
    weights = (g0, g1, -g0-g1)
    moments = sp.symbols("m0:7", real=True)
    base = [sum(g*a**(k+1) for g, a in zip(weights, endpoints))/(k+1) for k in range(7)]
    shifted = [sp.Poly((u-h)**k, u).as_expr() for k in range(7)]
    shifted_moments = [sum(coefficient*moments[j] for (j,), coefficient in sp.Poly(poly, u).terms())
                       for poly in shifted]
    h_variable = sum(a**2 for a in endpoints)
    for k in range(7):
        translated = sum(sp.binomial(k, j)*(-h)**(k-j)*moments[j] for j in range(k+1))
        check("S4", f"mu_{k}(h)", shifted_moments[k], translated, show=sp.expand(translated))
        exact = sum(g*(a-h)**(k+1) for g, a in zip(weights, endpoints))/(k+1)
        computed = translated.subs(dict(zip(moments, base)))
        check("S5", f"mu_{k}(h) - sum_i gamma_i (a_i-h)^{k+1}/{k+1}", computed, exact)
        derivative = sp.diff(exact,h)
        if k:
            check("36", f"d_h mu_{k}(h) + {k} mu_{k-1}(h)", derivative,
                  -sum(g*(a-h)**k for g,a in zip(weights,endpoints)))
        else:
            check("36", "d_h mu_0(h)", derivative)
        for i, (a, g) in enumerate(zip(endpoints, weights)):
            derivative = sp.diff(exact.subs(h, h_variable), a)
            expected = g*(a-h)**k - sp.diff(h_variable, a)*sum(gj*(aj-h)**k for gj,aj in zip(weights,endpoints))
            check("S6", f"d_a{i} mu_{k}(h(a)) - chain rule", derivative, expected.subs(h, h_variable))
    section("C. Translation of the bordered Hankel matrix",
            "n=2,3,4. L_n acts on the Hankel block and both borders. Matrix indices start at zero.")
    for n in (2, 3, 4):
        transform = shift_matrix(n, h)
        base_block = hankel(n, moments.__getitem__)
        shift_block = hankel(n, shifted_moments.__getitem__)
        initial = bordered(base_block, vec(endpoints[1], n).T, column(n, 0, z))
        final = bordered(shift_block, vec(endpoints[1]-h, n).T, column(n, h, z))
        change = sp.diag(transform, 1)
        check("S8", f"L_{n} F_0 - F_h", transform*column(n, 0, z), column(n, h, z))
        check("S10", f"Bord_{n}(h) - diag(L_{n},1) Bord_{n}(0) diag(L_{n},1)^T", final, change*initial*change.T)
        check("S10", f"det(L_{n})", transform.det(), 1, show=1)
        restored = shift_matrix(n, -h)*shift_block*shift_matrix(n, -h).T
        for i in range(n):
            for j in range(n):
                check("S60", f"[n={n}] restored Hankel entry ({i},{j})",
                      restored[i,j], moments[i+j], show=sp.expand(restored[i,j]))
        if n == 4:
            corner = sum(sp.binomial(6, j)*h**(6-j)*shifted_moments[j] for j in range(7))
            for k in range(1, 7):
                check("S61", f"[h^{k}] (B_0)_(3,3)", sp.expand(corner).coeff(h, k))
            check("S61", "(B_0)_(3,3)", corner, moments[6], show=sp.expand(corner))
    section("D. Adjacent Hankel minors and cofactor expansions",
            "Delta_n^(r) uses entries m_(i+j+r) for n=2,3,4. The integral column F uses h=1.")
    m0, m1, m2, m3, m4, m5, m6 = moments
    fourth = (
        m0*(m2*m4*m6-m2*m5**2-m3**2*m6+2*m3*m4*m5-m4**3)
        -m1**2*m4*m6+m1**2*m5**2+2*m1*m2*m3*m6-2*m1*m2*m4*m5
        -2*m1*m3**2*m5+2*m1*m3*m4**2-m2**3*m6+2*m2**2*m3*m5
        +m2**2*m4**2-3*m2*m3**2*m4+m3**4
    )
    expected = [m0*m2-m1**2, three_minor(*moments[:5]), fourth]
    for n, eq, target in zip((2, 3, 4), ("S59", "S62", "S63"), expected):
        computed = hankel(n, moments.__getitem__).det(method="domain-ge")
        check(eq, f"Delta_{n}^(0)", computed, target, show=sp.expand(computed))
        def minor(size, offset):
            return hankel(size, moments.__getitem__, offset).det(method="domain-ge")
        gap = minor(n-1, 0)*minor(n-1, 2)-minor(n-1, 1)**2
        check("S65" if n == 4 else "S64", f"Delta_{n-1}^(0) Delta_{n-1}^(2) - (Delta_{n-1}^(1))^2",
              gap, computed*minor(n-2, 2), show=sp.expand(gap))
    fields = column(4, 1, z)
    for j in range(4):
        desired = z**(2*j+1)/sp.Integer(2*j+1) if j == 0 else sum(
            sp.binomial(j, k)*(-1)**(j-k)*z**(2*k+1)/sp.Integer(2*k+1) for k in range(j+1))
        check("S66", f"F_{j}", fields[j], desired, show=fields[j])
    nu = sp.symbols("nu0:7")
    v0, v1, v2, v3, v4, v5 = nu[1:]
    expected_q3 = (v1*v3-v2**2, v1*v2-v0*v3, v0*v2-v1**2)
    expected_q4 = (
        three_minor(v1, v2, v3, v4, v5),
        -(v0*(v3*v5-v4**2)-v1*(v2*v5-v3*v4)+v2*(v2*v4-v3**2)),
        v0*(v2*v5-v3*v4)-v1*(v1*v5-v3**2)+v2*(v1*v4-v2*v3),
        -(v0*(v2*v4-v3**2)-v1*(v1*v4-v2*v3)+v2*(v1*v3-v2**2)),
    )
    tags = sp.Matrix(sp.symbols("F0:4"))
    for n, eq, target in ((3, "S67", expected_q3), (4, "S68", expected_q4)):
        computed = sp.expand(replace_column(hankel(n, nu.__getitem__), tags[:n, :]))
        for i in range(n):
            check(eq, f"[F{i}] Q_{n}", computed.coeff(tags[i]), target[i], show=sp.expand(target[i]))
        check(eq, f"Q_{n}(z)", computed, sum(tags[i]*target[i] for i in range(n)), show=computed)


def dale_matrix(n, spin, point=t):
    return hankel(n, lambda j: signed_moment(j, spin, point))


def dale_scalar(n, spin, point):
    matrix = hankel(n, lambda j: (point**(j+1)+(-1)**j*spin)/sp.Integer(j+1))
    return sp.cancel((1-spin)*point*matrix.cofactor(0, 0)/matrix.det(method="domain-ge"))


def kernel_pair(matrix, a, b):
    return (vec(a, matrix.rows).T*matrix*vec(b, matrix.rows))[0]


def scalar_equation(order, point, values):
    value, first, second = values
    return (point*(1+point)*second)**2 - 4*first*(point*first-value)*(-order**2+value-(1+point)*first)


def endpoint_identities():
    section("E. Endpoint kernels and the Cosgrove-Dale equation",
            "Weight c on (0,t) and 1 on (t,1). Symbolic c for n=2, c=-1 for n=3.\n"
            "C=M^(-1), D=det(M), lambda=1-c, phi(u)=A_phi+B_phi*u.\n"
            "A=K(t,t), b0=K(0,t), b1=K(1,t), e=K(0,1). Primes denote t derivatives. H subscripts denote derivatives in eta=(1-t)/t.")
    affine_a, affine_b = sp.symbols("A_phi B_phi")
    affine = affine_a + affine_b*u
    for n, spin in ((2, c), (3, sp.Integer(-1))):
        lam = 1-spin
        matrix = dale_matrix(n, spin)
        operator = sp.Matrix(n, n, lambda j, k: sp.expand(affine*sp.diff(u**k, u)).coeff(u, j))
        boundary = sum((g*affine.subs(u, a)*vec(a,n)*vec(a,n).T for a,g in ((0,-spin),(1,1),(t,-lam))),
                       sp.zeros(n))
        check("S11", f"[n={n}] P^T M + M P + B_phi M - endpoint sum",
              operator.T*matrix+matrix*operator+affine_b*matrix, boundary)
        determinant = matrix.det(method="domain-ge")
        inverse = matrix.inv(method="DM")
        check("S12", f"[n={n}] M' + lambda v(t) v(t)^T", matrix.diff(t), -lam*vec(t,n)*vec(t,n).T)
        check("S12", f"[n={n}] C' + C M' C", inverse.diff(t)+inverse*matrix.diff(t)*inverse)
        A = sp.cancel(kernel_pair(inverse, t, t))
        b0, b1, e = (sp.cancel(kernel_pair(inverse, a, b)) for a,b in ((0,t),(1,t),(0,1)))
        check("S12", f"[n={n}] D'/D + lambda A", determinant.diff(t)/determinant+lam*A)
        check("S13", f"[n={n}] A' + c b0^2 - b1^2", A.diff(t)+spin*b0**2-b1**2)
        check("S13", f"[n={n}] A - ct b0^2 - (1-t)b1^2", A-spin*t*b0**2-(1-t)*b1**2)
        H = sp.cancel(lam*(1-t)*A)
        H1 = sp.cancel(-t**2*H.diff(t))
        H2 = sp.cancel(-t**2*H1.diff(t))
        K00 = sp.cancel(kernel_pair(inverse, 0, 0))
        check("S14", f"[n={n}] c K(0,0) + H - n^2", spin*K00+H-n**2)
        check("S14", f"[n={n}] K(0,0) - e^2 + lambda t b0^2", K00-e**2+lam*t*b0**2)
        check("S14", f"[n={n}] (t b0)' - e b1", sp.diff(t*b0,t)-e*b1)
        point = (1-t)/t
        expressions = (
            (H1, lam*spin*t**2*b0**2),
            (point*H1-H, -lam*(1-t)**2*b1**2),
            (-n**2+H-(1+point)*H1, -spin*e**2),
            (H2, -2*lam*spin*t**3*b0*b1*e),
        )
        labels = ("H_eta", "eta H_eta - H", "-n^2 + H - (1+eta) H_eta", "H_etaeta")
        for label, (actual, target) in zip(labels, expressions):
            check("S15", f"[n={n}] ({label}) - endpoint kernel product", actual, target)
        check("S16", f"[n={n}] Cosgrove-Dale equation, left minus right", scalar_equation(n,point,(H,H1,H2)))
        scale = sp.Matrix(n,n,lambda i,j: sp.binomial(i,j)*(-1)**(i-j)/t**j if i >= j else 0)
        transformed = hankel(n, lambda k: (point**(k+1)+(-1)**k*spin)/sp.Integer(k+1))
        check("S17", f"[n={n}] M_D - t^(-1) L_* M L_*^T", transformed, scale*matrix*scale.T/t)
        check("S17", f"[n={n}] H - H_D", H, dale_scalar(n,spin,point))


def t_coefficients(expression, count):
    numerator, denominator = map(lambda value: sp.Poly(value, t), sp.fraction(sp.cancel(expression)))
    found = []
    for k in range(count):
        found.append((numerator.nth(k)-sum(denominator.nth(j)*found[k-j]
                                           for j in range(1, k+1)))/denominator.nth(0))
    return found


def sqrt_coefficients(coefficients, initial, label):
    values = [sp.Integer(initial)]
    check("S21", f"{label} beta_0^2 - f_0", values[0]**2-coefficients[0])
    for k in range(1, len(coefficients)):
        values.append((coefficients[k]-sum(values[j]*values[k-j] for j in range(1,k)))/(2*values[0]))
    return values


def taylor_reconstruction():
    section("F. Kernel polynomial from the Taylor coefficients of H",
            "c=-1. Expand at t=0 through degree 3 for n=2 and degree 8 for n=3. Compare the interpolated P(t,u) with the adjugate formula.")
    for n in (2, 3):
        limit = n*n-1
        point = (1-t)/t
        H = dale_scalar(n, -1, point)
        h_series = t_coefficients(H, limit+1)
        lam = h_series[0]/n**2
        spin = 1-lam
        A = [sum(h_series[:k+1])/lam for k in range(limit+1)]
        s0 = [(k+1)*(A[k]-A[k+1])/spin for k in range(limit)]
        s1 = [(k+1)*A[k] for k in range(limit)]
        beta0 = sqrt_coefficients(s0, n*n, f"[n={n}, b_0]")
        beta1 = sqrt_coefficients(s1, (-1)**(n-1)*n, f"[n={n}, b_1]")
        T = [sp.S.One]
        for k in range(limit):
            T.append(-lam*sum(A[j]*T[k-j] for j in range(k+1))/(k+1))
        legendre = [sp.diff(u**j*(u-1)**j, u, j).expand()/sp.factorial(j) for j in range(n)]
        if n == 3:
            for j, L in enumerate(legendre):
                norm = primitive(L**2,u,0,1)
                check("S18", f"||L_{j}||^2", norm, R(1,2*j+1), show=norm)
        polynomial = 0
        for node in range(1,n+1):
            a = R(node,n+1)
            evaluated = [L.subs(u,a) for L in legendre]
            initial = sp.Matrix((
                sum((2*j+1)*(-1)**j*evaluated[j] for j in range(n)),
                sum((2*j+1)*evaluated[j] for j in range(n)),
                -a*sum((2*j+1)*(-1)**j*evaluated[j] for j in range(n)),
            ))
            geometric = [-a**(-k-1) for k in range(limit+1)]
            coefficient_matrices = [
                sp.Matrix((
                    (0,0,lam*sum(beta0[j]*geometric[k-j] for j in range(k+1))),
                    (0,0,lam*sum(beta1[j]*geometric[k-j] for j in range(k+1))),
                    (spin*a*beta0[k],(1-a)*beta1[k],0),
                )) for k in range(limit)
            ]
            W = [initial]
            for k in range(limit):
                W.append(sum((coefficient_matrices[j]*W[k-j] for j in range(k+1)),sp.zeros(3,1))/(k+1))
            node_poly = sum(t**k*sum(T[j]*W[l][2]*geometric[k-j-l]
                                         for j in range(k+1) for l in range(k-j+1))
                            for k in range(limit+1))
            basis = sp.prod((u-R(i,n+1))/(a-R(i,n+1)) for i in range(1,n+1) if i != node)
            polynomial += node_poly*basis
        matrix = dale_matrix(n, spin)
        initial_determinant = matrix.subs(t,0).det()
        target = sp.expand(kernel_pair(matrix.adjugate(), t, u)/initial_determinant)
        check("20", f"[n={n}] T - Taylor polynomial of D(t)/D(0) through t^{limit}", sum(T[k]*t**k for k in range(limit+1)),
              (matrix.det(method="domain-ge")/initial_determinant).series(t,0,limit+1).removeO())
        check("S23", f"[n={n}] [t^{limit}] P", target.coeff(t,limit), n*lam**(n-1), show=target.coeff(t,limit))
        check("S24", f"[n={n}] P(t,u)", polynomial, target, show=sp.expand(polynomial))


def border_matrix(spin, point, s0, s1, cross):
    lam = 1-spin
    return sp.Matrix(((0,cross/s1,-lam*point*s0),
                      (spin*cross/s0,0,lam*(1-point)*s1),
                      (spin*point,1-point,0)))


def scalar_data(n, spin, point):
    H = dale_scalar(n, spin, eta)
    return tuple(sp.diff(H,eta,k).subs(eta,(1-point)/point) for k in range(4))


def solve_border(n, spin, point, data):
    H,H1,H2 = data[:3]
    lam = 1-spin
    aa = (1-point)/point
    check("14", f"[n={n}, c={spin}, H={H}] Cosgrove-Dale equation, left minus right", scalar_equation(n,aa,(H,H1,H2)))
    if H1*(H-aa*H1) == 0:
        raise ArithmeticError(f"H_eta (H-eta H_eta) = {H1*(H-aa*H1)}")
    s0 = H1/(lam*spin*point**2)
    s1 = (H-aa*H1)/(lam*(1-point)**2)
    cross = -H2/(2*lam*spin*point**3)
    matrix = border_matrix(spin,point,s0,s1,cross)
    X = sp.diag(0,1,point)
    spectral = sp.Symbol("s")
    check("S27", f"[n={n}, c={spin}, H={H}] det(sI-N)", matrix.charpoly(spectral).as_expr(),
          spectral*(spectral**2-n*n), show=spectral*(spectral**2-n*n))
    projector = matrix*(matrix+n*identity)/(2*n*n)
    leading = next(projector[:,j] for j in range(3) if any(projector[:,j]))
    coefficients = [leading]
    for k in range(n-1,0,-1):
        coefficients.append((k*identity-matrix).inv()*k*X*coefficients[-1])
    poly = sum((coefficient*u**k for k,coefficient in enumerate(reversed(coefficients))),sp.zeros(3,1))
    check("S26", f"[n={n}, c={spin}, H={H}] ((uI-X)Y)' - NY", ((u*identity-X)*poly).diff(u), matrix*poly)
    endpoints = poly.subs(u,point)
    obstruction = (s0*endpoints[1]-s1*endpoints[0])
    if obstruction == 0:
        poly = (poly*s0/endpoints[0]).applyfunc(sp.expand)
        check("29", f"[n={n}, c={spin}] Y(t)", poly.subs(u,point),
              sp.Matrix((s0,s1,H/(lam*(1-point)))), show=poly.subs(u,point))
    return matrix,X,poly,(s0,s1,cross),obstruction


def moment_data(poly, spin, point, n):
    boundary = sp.Matrix((poly[2].subs(u,0),poly[2].subs(u,1),1))
    X = sp.diag(0,1,point)
    moments = [poly.applyfunc(lambda entry: signed_integral(u**j*entry,spin,point)) for j in range(n)]
    differences = [array-X**j*boundary for j,array in enumerate(moments)]
    return moments,differences,boundary


def symbolic_border():
    section("G. Border matrix and moment recurrence",
            "X=diag(0,1,t). The three boundary terms come from 0, 1 and t. For j>=1, d_j is the integral moment vector minus its endpoint target.")
    s0,s1,star,beta0,beta1,j,Tj,Tp = sp.symbols("sigma0 sigma1 sigma_star beta0 beta1 j T_j T_prev")
    matrix = border_matrix(c,t,s0,s1,star)
    X = sp.diag(0,1,t)
    lam = 1-c
    V = sp.Matrix(((1-t)*s1,t*s0,-star))
    W = sp.Matrix(((1-t)*s0*s1,-c*t*s0*s1,-c*star/lam))
    check("S37", "z_L^T N", V.T*matrix, sp.zeros(1,3), show=(V.T*matrix).applyfunc(algebra))
    check("S42", "N z_R", matrix*W, sp.zeros(3,1), show=(matrix*W).applyfunc(algebra))
    Y0 = sp.Matrix((sp.Symbol("Y_0(0)"),star*beta0/s0,beta0))
    Y1 = sp.Matrix((star*beta1/s1,sp.Symbol("Y_1(1)"),beta1))
    Yt = sp.Matrix((s0,s1,c*t*s0+(1-t)*s1))
    boundary = (-c*(-X)*Y0,(identity-X)*Y1,-lam*(t*identity-X)*Yt)
    values = (beta0,beta1,1)
    for k in range(3):
        check("S40", f"boundary term at {('0', '1', 't')[k]}", boundary[k], matrix[:,k]*values[k], show=boundary[k])
    m0,m1,ms,r0,r1,rs = sp.symbols("m_j0 m_j1 m_jstar m_prev0 m_prev1 m_prevstar")
    moment = sp.Matrix((m0,m1,ms))
    previous = sp.Matrix((r0,r1,rs))
    assembled = matrix*moment+j*(moment-X*previous)-boundary[1]-Tj*boundary[2]
    target = (
        j*m0+star/s1*(m1-beta1)-lam*t*s0*(ms-Tj),
        c*star/s0*m0+j*(m1-beta1)+lam*(1-t)*s1*(ms-Tj)-j*(r1-beta1),
        c*t*m0+(1-t)*(m1-beta1)+j*(ms-Tj)-j*t*(rs-Tp),
    )
    vj = moment-sp.Matrix((0,beta1,Tj))
    vp = previous-sp.Matrix((0,beta1,Tp))
    recurrence = (matrix+j*identity)*vj-j*X*vp
    for k in range(3):
        check("S41a", f"moment recurrence row {k+1}, matrix product minus component expansion", (assembled[k]-target[k]).subs(Tj,t*Tp))
        check("S41a", f"recurrence row {k+1}, moment form minus moment-difference form", (target[k]-recurrence[k]).subs(Tj,t*Tp))
        record(f"[(N+jI)d_j-jXd_prev]_{k}", sp.expand(recurrence[k].subs({Tj:t**j,Tp:t**(j-1)})))


def rational_cases():
    section("H. Single-integral criterion for n=2,3",
            "c=-1, t=1/3. Compute the kernel by border recurrence and matrix inversion. The integration limits are x=5/3, y=1/3 and 1.")
    point = R(1,3)
    expected = {
        2: (-174+270*u)/47,
        3: (-46449+309960*u-302130*u**2)/11807,
    }
    expected_integrals = {
        2: -sp.Matrix((305,121,303))/94,
        3: -sp.Matrix((60585,73785,105975))/47228,
    }
    spin = -1
    for j,target in enumerate((R(1,3),R(7,18),R(25,81),R(79,324),R(241,1215))):
        check("S31", f"mu_{j}", signed_moment(j,spin,point),target,show=signed_moment(j,spin,point))
    raw_integrals = {}
    for n in (2,3):
        data = scalar_data(n,spin,point)
        matrix,X,poly,_,obstruction = solve_border(n,spin,point,data)
        check("30", f"[n={n}] endpoint determinant", obstruction)
        M = dale_matrix(n,spin,point)
        from_matrix = kernel_pair(M.inv(), point, u)
        check("S31", f"K_{n}(1/3,u;1/3)", poly[2], expected[n], show=poly[2])
        check("S31", f"[n={n}] Y_* - v(t)^T M^(-1) v(u)", poly[2], from_matrix)
        coefficients = sp.Matrix([poly[2].coeff(u,j) for j in range(n)])
        check("S32", f"[n={n}] M [K_{n}]", M*coefficients, vec(point,n), show=M*coefficients)
        integrals = sp.Matrix([primitive(poly[2].subs(u,(9*w*w-1)/24),w,0,a) for a in (R(5,3),point,1)])
        check("S33", f"[n={n}] (I(x), I(y), I(1))", integrals, expected_integrals[n], show=integrals)
        raw_integrals[n] = integrals
        _,diffs,_ = moment_data(poly,spin,point,n)
        for j,entry in enumerate(diffs):
            check("S43", f"[n={n}] d_{j}", entry, sp.zeros(3,1), show=entry)
        check("31", f"[n={n}] L(Y_0)-Y_*(0)", diffs[0][0])
    n = 2
    section("I. Endpoint determinant for affine scalar data",
            "n=2, c=-1, t=1/3. H=2-2*eta gives (H,H_eta,H_etaeta)=(-2,-2,0) at eta=2.")
    matrix,X,poly,target,obstruction = solve_border(n,spin,point,(-2,-2,0))
    monic = poly.applyfunc(lambda entry: sp.expand(entry/poly[2].coeff(u,1)))
    obstruction = target[0]*monic[1].subs(u,point)-target[1]*monic[0].subs(u,point)
    check("S34", "N", matrix, sp.Matrix(((0,0,-6),(0,0,3),(-point,2*point,0))),show=matrix)
    check("S34", "Y(u)", monic,sp.Matrix((R(8,3)-3*u,R(1,6)+3*u/2,u-R(4,9))),show=monic)
    check("S35", "(I-N)y_0", (identity-matrix)*monic.subs(u,0),sp.Matrix((0,R(3,2),point)),
          show=(identity-matrix)*monic.subs(u,0))
    check("S36", "endpoint determinant", obstruction,R(9,4),show=obstruction)
    data = scalar_data(n,spin,point)
    section("J. Single-integral test with a trial weight",
            "n=2, t=1/3. Use Dale scalar data from c=-1 and build the border with trial weight c=-2. The two interval integrals determine the compatible weight.")
    alternative = -2
    matrix,X,poly,_,obstruction = solve_border(n,alternative,point,data)
    check("30", "[c=-2] endpoint determinant", obstruction)
    target_poly = sp.Matrix((52200-65772*u,14976+10368*u,-16356+25380*u))/6627
    check("S51", "Y(u)", poly,target_poly,show=poly)
    moments,diffs,boundary = moment_data(poly,alternative,point,n)
    check("S51", "d", boundary,sp.Matrix((-R(116,47),R(64,47),1)),show=boundary)
    check("S52", "m_0", moments[0],sp.Matrix((-7308,1152,2820))/2209,show=moments[0])
    check("S52", "m_1", moments[1],sp.Matrix((-2088,8064,2068))/6627,show=moments[1])
    check("S52", "(d_0,d_1)", sp.Matrix.hstack(*diffs),
          sp.Matrix(((-1856,-696),(-1856,-320),(611,-47)))/2209,show=sp.Matrix.hstack(*diffs))
    check("S53", "N d_0", matrix*diffs[0],sp.zeros(3,1),show=matrix*diffs[0])
    check("S53", "(N+I)d_1", (matrix+identity)*diffs[1],X*diffs[0],show=X*diffs[0])
    check("S53", "(d_0)_0", diffs[0][0],-R(1856,2209),show=diffs[0][0])
    transformed = (1-alternative)*sp.diag(alternative,1,1)*poly
    upper = primitive(transformed[0],u,point,1)
    coefficient = transformed[2].subs(u,0)-primitive(transformed[0],u,0,point)
    check("S54", "integral_t^1 Yhat_0", upper,-R(11136,2209),show=upper)
    check("S54", "Yhat_*(0) - integral_0^t Yhat_0", coefficient,R(11136,2209),show=coefficient)
    check("S54", "c", upper/coefficient,-1,show=upper/coefficient)
    section("K. Third derivative at an exceptional point",
            "n=2, c=-20/7, t=1/3, eta=2. Compare the Dale and affine solutions through the third derivative.")
    special = -R(20,7)
    data = scalar_data(n,special,point)
    _,_,poly,_,obstruction = solve_border(n,special,point,data)
    check("30", "[c=-20/7] endpoint determinant", obstruction)
    M = dale_matrix(n,special,point)
    check("S55", "M", M,R(2,7)*sp.Matrix(((-1,1),(1,1))),show=M)
    check("S55", "M^(-1)", M.inv(),R(7,4)*sp.Matrix(((-1,1),(1,1))),show=M.inv())
    check("S55", "K(0,1)", kernel_pair(M.inv(),0,1))
    check("S56", "Y(u)", poly,sp.Matrix((R(49,24)*(1-u),R(49,12)*u,-R(7,6)+R(7,3)*u)),show=poly)
    integral = signed_integral(poly[0],special,point)
    check("S56", "L(Y_0)", integral,-R(7,6),show=integral)
    check("S56", "L(Y_0)-Y_*(0)", integral,poly[2].subs(u,0))
    weighted = hankel(n-1,lambda k: signed_moment(k+1,special,point)-signed_moment(k+2,special,point))
    check("S56h", "D_tilde_(n-1)(1/3)", weighted.det())
    check("S56h", "(H,H_eta,H_etaeta,H_etaetaeta)(2)",
          sp.Matrix(data),sp.Matrix((-1,-R(5,3),0,-R(35,54))),show=data)
    affine = 4-R(5,3)*(1+eta)
    check("S56h", "H_aff'''(2)", affine.diff(eta,3).subs(eta,2))
    check("S56h", "CD[H_aff]", scalar_equation(n,eta,(affine,affine.diff(eta),affine.diff(eta,2))))
    affine_data = tuple(affine.diff(eta,j).subs(eta,2) for j in range(3))
    check("S56h", "(H_aff,H_aff',H_aff'')(2)", sp.Matrix(affine_data),sp.Matrix(data[:3]),show=affine_data)
    H,H1,_,H3 = data
    check("34a", "H_Dale,etaetaeta(2)",H3,-2*H1*(2*H1-H)/(2**2*(1+2)),show=H3)
    return raw_integrals


def interlacing():
    section("L. Counts and interlacing of poles and exceptional points",
            "c=-1, n=1,2,3,4. Isolate all roots of D (poles t_i) and D_tilde (exceptional points s_i) in (0,1). Equal interval bounds give an exact rational root.")
    spin = -1
    for n in range(1,5):
        matrix = dale_matrix(n,spin)
        polynomial = sp.Poly(matrix.det(method="domain-ge"),t)
        smaller = hankel(n-1,lambda j: signed_moment(j+1,spin,t)-signed_moment(j+2,spin,t))
        reduced = sp.Poly(smaller.det(method="domain-ge"),t)
        check("34b", f"[n={n}] e D - (-1)^(n-1) D_tilde", kernel_pair(matrix.adjugate(),0,1),
              (-1)**(n-1)*reduced.as_expr())
        root_data = [
            poly.intervals(eps=R(1,10**10),inf=0,sup=1) for poly in (polynomial,reduced)
        ]
        poles, exceptional = [[interval for interval,multiplicity in entries] for entries in root_data]
        for roots,expected_count in zip(root_data,(n,n-1)):
            if len(roots) != expected_count or any(mult != 1 or lo <= 0 or hi >= 1 for (lo,hi),mult in roots):
                raise ArithmeticError(f"n={n}: expected {expected_count} simple roots in (0,1), found {formatted(roots)}")
        results.append(f"PASS | n={n}: simple roots in (0,1), counts {n} and {n-1}")
        if any(not (poles[i][1] < lo <= hi < poles[i+1][0]) for i,(lo,hi) in enumerate(exceptional)):
            raise ArithmeticError(f"n={n}: root intervals do not interlace: {formatted((poles,exceptional))}")
        if exceptional:
            results.append(f"PASS | n={n}: each exceptional root lies between successive poles")
        record(f"[n={n}] (pole count, exceptional point count)", (len(poles),len(exceptional)))
        record(f"[n={n}] D", sp.factor(polynomial.as_expr()))
        record(f"[n={n}] D_tilde", sp.factor(reduced.as_expr()))
        record(f"[n={n}] isolating intervals for poles t_i", poles)
        record(f"[n={n}] isolating intervals for exceptional points s_i", exceptional)


def physical_matrix(n, shift, X, Y, P, Q):
    return hankel(n,lambda j: (P**2*(X**2-shift)**(j+1)+Q**2*(Y**2-shift)**(j+1)
                              -(1-shift)**(j+1))/sp.Integer(j+1))


def calQ(n, shift, X, Y, P, Q, limit):
    B = physical_matrix(n,shift,X,Y,P,Q)
    return -bordered(B,vec(1-shift,n).T,column(n,shift,limit)).det(method="domain-ge")


def hori_column(n, value):
    coefficients = [sp.binomial(-R(1,2),j) for j in range(n)]
    return sp.Matrix([
        value*sum(coefficients[k]*(value**2-1)**k for k in range(j+1))/((2*j+1)*coefficients[j])
        for j in range(n)
    ])


def representations(integrals):
    section("M. Kernel, Vein and Yamazaki-Hori representations",
            "x=5/3, y=1/3, p=3/5, q=4/5, n=1,2,3,4. Compare G_R, G_I and F at h=0 (Vein), h=1 (Yamazaki-Hori) and h=2/5.")
    X,Y,P,Q = R(5,3),R(1,3),R(3,5),R(4,5)
    interval = X**2-Y**2
    point = (1-Y**2)/interval
    spin = -Q**2/P**2
    a = (w**2-Y**2)/interval
    for j, (lhs,rhs) in enumerate(zip(hori_column(4,z),column(4,1,z))):
        check("S72", f"F_{j}(z)", lhs, rhs, show=sp.expand(lhs))
    for n in range(1,5):
        B0 = physical_matrix(n,0,X,Y,P,Q)
        V = sp.Matrix(n,n,lambda i,j: sp.binomial(i,j)*Y**(2*(i-j))*interval**j if i >= j else 0)
        matrix = dale_matrix(n,spin,point)
        D0 = dale_matrix(n,spin,0).det()
        check("S70", f"[n={n}] B_0 - p^2 ell V M V^T", B0,P**2*interval*V*matrix*V.T)
        K_poly = kernel_pair(matrix.adjugate(),point,u)/D0
        common = P**(2*(n-1))*interval**(n*n-1)*D0
        matrix_hori = hankel(n, lambda j: (P**2*(X**2-1)**(j+1)+Q**2*(Y**2-1)**(j+1))/sp.Integer(j+1))
        factor = matrix_hori.det(method="domain-ge")
        for limit, prefactor, label in ((X,P,"G_R"),(Y,-Q,"G_I"),(sp.S.One,sp.S.One,"F")):
            from_kernel = prefactor*common*primitive(K_poly.subs(u,a),w,0,limit)
            from_vein = prefactor*calQ(n,0,X,Y,P,Q,limit)
            from_hori = prefactor*replace_column(matrix_hori,hori_column(n,limit))
            inverse_hori = prefactor*(matrix_hori.inv()*hori_column(n,limit))[0]
            check("S71", f"[n={n}] {label}_K - {label}_Vein", from_kernel, from_vein)
            check("S73", f"[n={n}] {label}_Vein - {label}_Hori", from_vein, from_hori)
            check("49", f"[n={n}] {label}/det(B_1)", from_hori/factor,inverse_hori,show=inverse_hori)
            check("38", f"[n={n}] {label}_(h=2/5) - {label}_(h=0)", prefactor*calQ(n,R(2,5),X,Y,P,Q,limit),from_vein)
    section("N. Complex potentials from three integrals",
            "x=5/3, y=1/3, p=q=1/sqrt(2), c=-1. Evaluate xi_2 and xi_3 from I(x), I(y) and I(1). In the output values, I is the imaginary unit.")
    exact = sp.simplify((integrals[2][0]-I*integrals[2][1])/(sp.sqrt(2)*integrals[2][2]))
    check("S79", "xi_2", exact, (305-I*121)/(303*sp.sqrt(2)),show=exact)
    exact3 = sp.simplify((integrals[3][0]-I*integrals[3][1])/(sp.sqrt(2)*integrals[3][2]))
    record("xi_3", exact3)


def physical_reduce(expression):
    return sp.rem(sp.expand(expression),q**2+p**2-1,q).expand()


def divergence(expression):
    return sp.diff((x*x-1)*sp.diff(expression,x),x)+sp.diff((1-y*y)*sp.diff(expression,y),y)


def gradient(left,right):
    return (x*x-1)*sp.diff(left,x)*sp.diff(right,x)+(1-y*y)*sp.diff(left,y)*sp.diff(right,y)


def differential_ernst():
    section("O. Ernst equation for the Tomimatsu-Sato and Kerr potentials",
            "Real x, y, p, q with p^2+q^2=1. Check the numerator and denominator for n=2, then the real and imaginary parts of the equation after clearing denominators. The Kerr check uses n=1.")
    ax,ay = x*x-1,y*y-1
    a,b = p*x*ax,q*y*ay
    RR = p*p*x**4+q*q*y**4-1
    SS = 2*p*q*x*y*(x*x-y*y)
    delta = ax-ay
    m1 = p*p*ax+q*q*ay
    m2 = p*p*ax**2+q*q*ay**2
    omega = p*p*ax**3+q*q*ay**3
    numerator,denominator = RR-I*SS,2*(a+I*b)
    quotient = numerator/denominator
    B = physical_matrix(2,1,x,y,p,q)
    Qx,Qy,Q1 = [replace_column(B,column(2,1,limit)) for limit in (x,y,1)]
    check("S77","6 p Q_2(x) - Ra + Sb",6*p*Qx,RR*a-SS*b,reduce=physical_reduce)
    check("S77","6 q Q_2(y) - Rb - Sa",6*q*Qy,RR*b+SS*a,reduce=physical_reduce)
    check("S78","3 Q_2(1) - a^2 - b^2",3*Q1,a*a+b*b,reduce=physical_reduce)
    check("S78","D_2[p Q_2(x)-i q Q_2(y)] - N_2 Q_2(1)",
          denominator*(p*Qx-I*q*Qy), numerator*Q1,reduce=physical_reduce)
    norm = sp.expand(numerator*sp.conjugate(numerator)-denominator*sp.conjugate(denominator))
    expanded_norm = p**4*ax**4+q**4*ay**4+p*p*q*q*ax*ay*(4*ax**2-6*ax*ay+4*ay**2)
    factored_norm = m1*omega+3*p*p*q*q*ax*ay*delta**2
    check("S78a","T_2",norm,expanded_norm,show=expanded_norm,reduce=physical_reduce)
    check("S78a","T_2 - M_1 Omega - 3 p^2 q^2 alpha_x alpha_y delta^2",
          norm,factored_norm,reduce=physical_reduce)
    psi = [sp.expand(denominator*sp.diff(numerator,var)-numerator*sp.diff(denominator,var)) for var in (x,y)]
    direct = [sp.cancel(sp.diff(quotient,var)*denominator**2) for var in (x,y)]
    for var,formula,target in zip((x,y),direct,psi):
        check("S78d",f"D_2^2 d_{var} xi_2 - Psi_{var}",formula,target,reduce=physical_reduce)
    psix_r,psix_i = psi[0].as_real_imag()
    psiy_r,psiy_i = psi[1].as_real_imag()
    check("S78b","Im(Psi_x)",psix_i,reduce=physical_reduce)
    check("S78b","Re(Psi_y)",psiy_r,reduce=physical_reduce)
    cross_x = 4*p*p*q*x*y*(-ax*(3*x*x-y*y)+2*x*x*ay+(3*x*x-1)*(x*x-y*y))
    cross_y = 4*p*q*q*x*y*(2*y*y*ax+ay*(x*x-3*y*y)-(3*y*y-1)*(x*x-y*y))
    check("S78b","Im(Psi_x) - expanded bracket",psix_i,cross_x,reduce=physical_reduce)
    check("S78b","Re(Psi_y) - expanded bracket",psiy_r,cross_y,reduce=physical_reduce)
    phi_x = omega+3*q*q*ay**2*delta
    phi_y = omega-3*p*p*ax**2*delta
    check("S78c","Re(Psi_x)",psix_r,2*p*phi_x,show=2*p*phi_x,reduce=physical_reduce)
    check("S78c","Im(Psi_y)",psiy_i,2*q*phi_y,show=2*q*phi_y,reduce=physical_reduce)
    check("S78e","(Phi_x)_x - 6x M_2",sp.diff(phi_x,x),6*x*m2)
    check("S78e","(Phi_y)_y - 6y M_2",sp.diff(phi_y,y),6*y*m2)
    L = sp.expand(denominator*(sp.diff(ax*direct[0],x)-sp.diff(ay*direct[1],y))
                  -2*(ax*denominator.diff(x)*direct[0]-ay*denominator.diff(y)*direct[1]))
    J = sp.expand(ax*direct[0]**2-ay*direct[1]**2)
    LR,LI = L.as_real_imag()
    JR,JI = J.as_real_imag()
    lmixed = m1*omega-m2**2
    check("S78e","M_1 Omega - M_2^2",lmixed,p*p*q*q*ax*ay*delta**2,show=p*p*q*q*ax*ay*delta**2)
    lr_open = p*p*ax*((1-2*x*x)*phi_x+3*x*x*ax*m2)+q*q*ay*((1-2*y*y)*phi_y+3*y*y*ay*m2)
    lr_factored = -(2*m2+m1)*omega+3*p*p*q*q*ax*ay*delta**2+3*m2*(omega+m2)
    check("S78e","Re(L_2)/8 - expanded terms",LR/8,lr_open,reduce=physical_reduce)
    check("S78e","Re(L_2)/8 - collected terms",LR/8,lr_factored,reduce=physical_reduce)
    check("S78e","Re(L_2)",LR,8*RR*omega,show=8*RR*omega,reduce=physical_reduce)
    li_open = 8*p*q*x*y*(ay*(phi_x+3*ax*m2)-ax*(phi_y+3*ay*m2))
    li_factored = 8*p*q*x*y*((ay-ax)*omega+3*delta*(q*q*ay**3+p*p*ax**3))
    check("S78f","Im(L_2) - expanded terms",LI,li_open,reduce=physical_reduce)
    check("S78f","Im(L_2) - collected terms",LI,li_factored,reduce=physical_reduce)
    check("S78f","Im(L_2)",LI,8*SS*omega,show=8*SS*omega,reduce=physical_reduce)
    j_open = p*p*ax*phi_x**2+q*q*ay*phi_y**2
    j_factored = (m1*omega**2+6*p*p*q*q*ax*ay*(ay-ax)*delta*omega
                  +9*p*p*q*q*ax*ay*delta**2*(q*q*ay**3+p*p*ax**3))
    check("S78g","Im(J_2)",JI,reduce=physical_reduce)
    check("S78g","J_2/4 - expanded squares",JR/4,j_open,reduce=physical_reduce)
    check("S78g","J_2/4 - collected terms",JR/4,j_factored,reduce=physical_reduce)
    check("S78g","J_2",JR,4*omega*factored_norm,show=4*omega*factored_norm,reduce=physical_reduce)
    reduced_norm,reduced_l,reduced_j,reduced_conjugate = map(
        physical_reduce,(norm,L,J,sp.conjugate(numerator)))
    actual = sp.expand(reduced_norm*reduced_l-2*reduced_conjugate*reduced_j)
    actual_r,actual_i = actual.as_real_imag()
    check("S78h","Re(T_2 L_2 - 2 conj(N_2) J_2)",actual_r,reduce=physical_reduce)
    check("S78h","Im(T_2 L_2 - 2 conj(N_2) J_2)",actual_i,reduce=physical_reduce)
    kerr = p*x-I*q*y
    check("1","Ernst[xi_1]",(kerr*sp.conjugate(kerr)-1)*divergence(kerr)
          -2*sp.conjugate(kerr)*gradient(kerr,kerr),reduce=physical_reduce)


def static_specialization():
    section("P. Static Ernst potential",
            "p=1, q=0, n=1,2,3,4. Evaluate P_- and P_+ at the endpoint x=1, then form E=P_-/P_+ and its logarithmic derivative.")
    chi = x*x-1
    for n in range(1,5):
        hilbert = dale_matrix(n,0,0)
        k = kernel_pair(hilbert.inv(),0,u)
        A = kernel_pair(dale_matrix(n,0).inv(),t,t)
        check("S80", f"[n={n}] (1-t)A", (1-t)*A,n**2,show=n**2)
        check("S81", f"[n={n}] integral_0^1 k",primitive(k,u,0,1),1,show=1)
        polynomials = [sum(k.coeff(u,j)*chi**(n-1-j)*primitive((w*w-1)**j,w,limit,x)
                           for j in range(n)) for limit in (1,-1)]
        minus,plus = map(sp.expand,polynomials)
        record(f"[n={n}] P_-(x)",sp.factor(minus))
        record(f"[n={n}] P_+(x)",sp.factor(plus))
        check("S80",f"[n={n}] P_-(-x) + P_+(x)",minus.subs(x,-x)+plus)
        check("S81",f"[n={n}] lim P_-(x)/(x-1)^n",sp.cancel(minus/(x-1)**n).subs(x,1),
              2**(n-1),show=2**(n-1))
        plus_value = (2*n-1)*sp.binomial(2*n-2,n-1)*primitive((1-w*w)**(n-1),w,-1,1)
        check("S81",f"[n={n}] P_+(1)",plus.subs(x,1),plus_value,show=plus_value)
        check("S82",f"[n={n}] P_-(x)/P_+(x)",minus/plus,((x-1)/(x+1))**n,
              show=((x-1)/(x+1))**n)
        check("S82",f"[n={n}] (x^2-1) d_x log(E)",chi*(minus.diff(x)/minus-plus.diff(x)/plus),
              2*n,show=2*n)


def run():
    explicit_expansions()
    generic_moments()
    endpoint_identities()
    taylor_reconstruction()
    symbolic_border()
    values = rational_cases()
    interlacing()
    representations(values)
    differential_ernst()
    static_specialization()


if __name__ == "__main__":
    failures = 0
    try:
        run()
    except Exception as error:
        failures = 1
        results.append(f"FAIL | {type(error).__name__}: {error}")
        raise
    finally:
        passes = sum(line.startswith("PASS | ") for line in results)
        results.extend(("", f"SUMMARY | PASS={passes}; FAIL_OR_ERROR={failures}",
                        "OVERALL FAIL" if failures else "OVERALL PASS"))
        Path(__file__).with_suffix(".txt").write_text("\n".join(results) + "\n", encoding="utf-8")

