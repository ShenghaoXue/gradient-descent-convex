"""Numerical oracles, course recurrences, and failure/status contracts."""
import numpy as np
import pytest
from gradient_descent_convex.gradient_descent import GradientDescent
from gradient_descent_convex.momentum import HeavyBall, Nesterov
from gradient_descent_convex.projected_gradient import ProjectedGradientDescent
from gradient_descent_convex.newton import Newton
from gradient_descent_convex.conjugate_gradient import (
    ConjugateGradient, NonlinearConjugateGradient, conjugate_directions)
from gradient_descent_convex.subgradient import SubgradientDescent
from gradient_descent_convex.line_search import exact_quadratic_step


def quadratic(A, b):
    return lambda x: .5*x@A@x-b@x, lambda x: A@x-b


@pytest.mark.parametrize('n', [20,100])
@pytest.mark.parametrize('kind', ['gd','heavy','nesterov','newton','cg_v0','cg_v1'])
def test_course_diagonal_quadratics(n,kind):
    A,b=np.diag(np.arange(1,n+1,dtype=float)),np.ones(n)
    fun,grad=quadratic(A,b)
    if kind.startswith('cg_'):
        result=ConjugateGradient(variant=kind[3:],tol=1e-9,rtol=0).solve(A,b)
    else:
        cls={'gd':GradientDescent,'heavy':HeavyBall,'nesterov':Nesterov,'newton':Newton}[kind]
        kwargs={'max_iter':5000,'tol':1e-7}
        if kind!='newton':
            kwargs['step_size']=1/n
        solver=cls(**kwargs)
        result=solver.minimize(fun,grad,np.zeros(n),**({'hess':lambda x:A} if kind=='newton' else {}))
    assert result.success,result.message
    np.testing.assert_allclose(result.x,1/np.arange(1,n+1),atol=2e-7)
    assert result.history[0].iteration==0
    assert result.history[-1].iteration==result.nit
    assert all(a.elapsed_time<=b.elapsed_time for a,b in zip(result.history,result.history[1:]))


@pytest.mark.parametrize('variant',['v0','v1'])
def test_cg_dense_and_callable(variant):
    rng=np.random.default_rng(10)
    Q=rng.normal(size=(8,8)); A=Q.T@Q+.5*np.eye(8)
    b=rng.normal(size=8); x0=rng.normal(size=8)
    solver=ConjugateGradient(variant=variant,tol=1e-10,rtol=0)
    dense=solver.solve(A,b,x0)
    op=solver.solve(lambda x:A@x,b,x0,dimension=8)
    assert dense.success and op.success
    np.testing.assert_allclose(dense.x,np.linalg.solve(A,b),atol=1e-9)
    np.testing.assert_allclose(op.x,dense.x,atol=1e-9)
    assert dense.history[-1].residual_norm==pytest.approx(np.linalg.norm(A@dense.x-b))
    assert dense.nmatvec>0


def test_cg_stationary_and_validation():
    result=ConjugateGradient().solve(np.eye(2),np.ones(2),np.ones(2))
    assert result.nit==0 and result.success
    with pytest.raises(ValueError,match='dimension'):
        ConjugateGradient().solve(lambda x:x,np.ones(2))
    with pytest.raises(ValueError,match='symmetric'):
        ConjugateGradient().solve([[1,2],[0,1]],np.ones(2))
    result=ConjugateGradient().solve(-np.eye(2),np.ones(2))
    assert result.status=='invalid_curvature' and not result.success


@pytest.mark.parametrize('cls,answer',[(GradientDescent,[.5,1.25]),
    (HeavyBall,[.35,1.2]),(Nesterov,[.5,1.225])])
def test_hw6_two_step_updates(cls,answer):
    A,b=np.diag([2.,1.]),np.ones(2)
    f,g=quadratic(A,b)
    kwargs={'step_size':.5,'max_iter':2,'tol':0.,'store_iterates':True}
    if cls!=GradientDescent: kwargs['momentum']=.1
    result=cls(**kwargs).minimize(f,g,[2,2])
    np.testing.assert_allclose(result.iterates[1],[.5,1.5])
    np.testing.assert_allclose(result.x,answer)
    assert result.nit==2 and result.status=='max_iter'


@pytest.mark.parametrize('geometry,expected',[
    ('l2',[-2.,2.,-1.]),('l1',[-2.,0.,0.]),('linf',[-5.,5.,-5.])])
def test_course_directions_and_tie_breaking(geometry,expected):
    g=np.array([2.,-2.,1.])
    result=GradientDescent(step_size=1.,geometry=geometry,max_iter=1,tol=0).minimize(
        lambda x:x@g,lambda x:g,np.zeros(3))
    np.testing.assert_array_equal(result.x,expected)
    if geometry=='l1': np.testing.assert_array_equal(result.coordinate_counts,[1,0,0])


def test_supplied_conjugate_directions_allow_signed_steps():
    A=np.array([[3.,1.],[1.,2.]])
    b=np.array([1.,-2.]); _,Q=np.linalg.eigh(A)
    directions=Q.T * (-np.sign(Q.T@b))[:,None]
    result=conjugate_directions(A,b,directions,store_iterates=True)
    assert result.success and result.nit==2
    np.testing.assert_allclose(result.x,np.linalg.solve(A,b),atol=1e-12)
    assert any(h.step_size<0 for h in result.history[1:])
    with pytest.raises(ValueError,match='A-conjugate'):
        conjugate_directions(A,b,np.eye(2))
    incomplete=conjugate_directions(A,b,Q.T[:1])
    assert incomplete.status=='directions_exhausted'


def test_nonlinear_fr_matches_linear_cg_with_exact_search():
    A=np.array([[4.,1.,0.],[1.,3.,.5],[0.,.5,2.]])
    b=np.array([1.,-3.,2.]); f,g=quadratic(A,b)
    nonlinear=NonlinearConjugateGradient(tol=1e-10,max_iter=3,store_iterates=True,
        line_search=lambda fun,x,p,g,value:exact_quadratic_step(g,p,A)).minimize(f,g,np.zeros(3))
    linear=ConjugateGradient(tol=1e-10,rtol=0,store_iterates=True).solve(A,b)
    assert nonlinear.success
    np.testing.assert_allclose(nonlinear.iterates,linear.iterates,atol=1e-12)


def test_nonlinear_fr_armijo_safeguard_converges():
    A=np.diag([1.,10.]); f,g=quadratic(A,np.ones(2))
    result=NonlinearConjugateGradient(max_iter=2000,tol=1e-6).minimize(f,g,[3,-2])
    assert result.success
    np.testing.assert_allclose(result.x,[1,.1],atol=1e-6)


def test_hw4_projected_mapping_not_raw_gradient():
    f=lambda x:(x[0]-2)**2+(x[1]-2)**2-x[0]*x[1]
    g=lambda x:np.array([2*x[0]-x[1]-4,2*x[1]-x[0]-4])
    result=ProjectedGradientDescent(step_size=.001,max_iter=175,tol=1e-10).minimize(
        f,g,[.5,.5],project=lambda x:np.clip(x,0,1))
    assert result.success and result.nit==155
    np.testing.assert_allclose(result.x,[1,1])
    assert result.fun==pytest.approx(1.)
    assert result.history[-1].grad_norm>4
    assert result.history[-1].projected_grad_norm==0


def test_matrix_projected_nonconvex_fixed_point():
    target=np.diag([3.,2.,1.])
    def project(x):
        u,s,v=np.linalg.svd(x,full_matrices=False)
        return (u[:,:1]*s[:1])@v[:1]
    result=ProjectedGradientDescent(step_size=1.).minimize(
        lambda x:.5*np.sum((x-target)**2),lambda x:x-target,np.eye(3),project=project,convex=False)
    assert result.status=='stationary'
    np.testing.assert_allclose(result.x,np.diag([3.,0.,0.]))
    assert 'no global' in result.message


def test_full_damped_and_failed_newton():
    A=np.diag([2.,3.]); f,g=quadratic(A,np.ones(2))
    full=Newton(tol=1e-12).minimize(f,g,[2,2],hess=lambda x:A)
    damped=Newton(step_size=.5,max_iter=100,tol=1e-9).minimize(f,g,[2,2],hess=lambda x:A)
    armijo=Newton(line_search='armijo').minimize(f,g,[2,2],hess=lambda x:A)
    assert full.nit==1 and full.nhev==1 and full.success and damped.success and armijo.success
    singular=Newton().minimize(lambda x:x[0],lambda x:np.ones(1),[1],hess=lambda x:np.zeros((1,1)))
    assert singular.status=='singular_hessian'
    invalid=Newton(line_search='armijo').minimize(lambda x:-x[0]**2,lambda x:-2*x,[1],hess=lambda x:-2*np.eye(1))
    assert invalid.status=='invalid_curvature'


def test_reusing_solver_resets_state_and_averaging_range():
    solver=HeavyBall(step_size=.1,momentum=.5,max_iter=3,tol=0,average=True,store_iterates=True)
    f=lambda x:.5*x@x; g=lambda x:x
    first=solver.minimize(f,g,[1,2]); second=solver.minimize(f,g,[1,2])
    np.testing.assert_array_equal(first.x,second.x)
    np.testing.assert_allclose(first.average_x,np.mean(first.iterates[:-1],axis=0))
    np.testing.assert_array_equal(first.best_x,first.x)
    sparse=GradientDescent(step_size=.1,max_iter=5,tol=0,record_every=2,store_iterates=True).minimize(f,g,[1])
    assert [h.iteration for h in sparse.history]==[0,2,4,5]
    assert len(sparse.iterates)==len(sparse.history)


def test_subgradient_budget_and_nonmonotonic_history():
    f=lambda x:abs(x[0]); sub=lambda x:np.sign(x)
    result=SubgradientDescent(step_size=.7,max_iter=4,average=True).minimize(f,sub,[1.])
    assert result.nit==4 and result.status=='max_iter'
    assert any(b.value>a.value for a,b in zip(result.history,result.history[1:]))
    assert result.best_fun==pytest.approx(.3)
    stationary=SubgradientDescent().minimize(f,sub,[0.])
    assert stationary.nit==0 and stationary.status=='stationary'


def test_callable_schedule_and_zero_gradient_skip_step_rule():
    calls=[]
    def step(k,x,value,g):
        calls.append(k); return .1/(k+1)
    result=GradientDescent(step_size=step,max_iter=3,tol=0).minimize(lambda x:.5*x@x,lambda x:x,[1])
    assert calls==[0,1,2] and result.nit==3
    calls.clear()
    result=GradientDescent(step_size=step).minimize(lambda x:.5*x@x,lambda x:x,[0])
    assert not calls and result.success


def test_failure_statuses_and_evaluation_counts():
    f=lambda x:.5*x@x; g=lambda x:x
    result=GradientDescent(line_search='armijo',line_search_options={'initial_step':100.,'max_backtracks':0}).minimize(f,g,[1])
    assert result.status=='line_search_failed' and result.nit==0
    assert result.nfev>=2
    nonfinite=GradientDescent().minimize(lambda x:float('inf'),g,[1])
    assert nonfinite.status=='nonfinite' and not nonfinite.success
    initial=GradientDescent(max_iter=0).minimize(f,g,[1])
    assert initial.status=='max_iter' and initial.nit==0
    assert initial.nfev==initial.njev==1


@pytest.mark.parametrize('kwargs',[{'max_iter':-1},{'record_every':0},{'tol':-1},{'step_size':0},{'geometry':'bad'}])
def test_invalid_solver_configuration(kwargs):
    with pytest.raises(ValueError):
        GradientDescent(**kwargs).minimize(lambda x:x@x,lambda x:2*x,[1])


def test_armijo_rejects_nonfinite_trial_and_keeps_shrinking():
    def fun(x):
        return float('inf') if abs(x[0])>=2 else (x[0]-1.)**2
    result=GradientDescent(line_search='armijo',line_search_options={'initial_step':10.},max_iter=1).minimize(
        fun,lambda x:2*(x-1),[0.])
    assert result.nit==1 and np.isfinite(result.fun)
    assert result.nfev>3


@pytest.mark.parametrize('geometry',['l2','l1','linf'])
def test_exact_search_geometries_solve_spd_quadratic(geometry):
    A=np.array([[3.,.5],[.5,1.]])
    b=np.array([1.,-2.]); f,g=quadratic(A,b)
    result=GradientDescent(geometry=geometry,tol=1e-7,max_iter=1000,
        line_search=lambda fun,x,p,g,value:exact_quadratic_step(g,p,A)).minimize(f,g,[2,3])
    assert result.success
    np.testing.assert_allclose(result.x,np.linalg.solve(A,b),atol=1e-7)


def test_nonfinite_derivatives_are_reported():
    result=GradientDescent().minimize(lambda x:1.,lambda x:np.full_like(x,np.nan),[1.])
    assert result.status=='nonfinite' and result.nit==0
    result=Newton().minimize(lambda x:x@x,lambda x:2*x,[1.],hess=lambda x:np.array([[np.inf]]))
    assert result.status=='nonfinite' and result.nhev==1
    result=ConjugateGradient().solve(lambda x:np.full_like(x,np.nan),np.ones(2),dimension=2)
    assert result.status=='nonfinite' and result.nmatvec==1


def test_supplied_directions_starting_at_optimum_and_curvature_failure():
    result=conjugate_directions(np.eye(2),np.ones(2),np.eye(2),x0=np.ones(2))
    assert result.success and result.nit==0
    result=conjugate_directions(-np.eye(2),np.ones(2),np.eye(2))
    assert result.status=='invalid_curvature' and np.isfinite(result.history[0].value)
