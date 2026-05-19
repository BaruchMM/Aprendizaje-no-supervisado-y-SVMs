import numpy as np
import scipy as sp

class PCAEM:
  def __init__(self,
               n_comp,
               n_iter = 10):
    self.n_comp = n_comp
    self.n_iter = n_iter

  def paso_E(self, U, Xtilde):
    # Debido a que U^\top U = I, es posible simplicar a Ztilde = U.T @ Xtilde,
    # aunque no dan soluciones idénticas
    Ztilde = np.linalg.solve(U.T @ U, U.T @ Xtilde)

    return Ztilde

  def paso_M(self,
             Ztilde,
             Xtilde):
    # para evitar la inversa resolvemos para
    # A el siguiente sistema: (Ztilde Ztilde^T) A = Ztilde X,
    # donde U = A^T
    A = np.linalg.solve(Ztilde @ Ztilde.T, Ztilde @ Xtilde.T)

    return A.T

  def reconstruction_error(self,
                           U,
                           Xtilde):
    # proyectamos Xtilde a Ztilde usando U actual
    Ztilde = self.paso_E(U, Xtilde)

    # Obtenemos reconstrucción usando Ztilde
    Xrec = U @ Ztilde

    # calculamos distancia euclidiana
    return np.linalg.norm(Xtilde - Xrec, 'fro')**2

  def compute_components(self,
                         U,
                         Xtilde):
    # proyectamos Xtilde a Ztilde usando U actual
    Ztilde = self.paso_E(U, Xtilde)

    # calculamos la varianza de los datos proyectados
    vars = np.var(Ztilde, axis = 1)

    # orden creciente de varianza
    idx = np.argsort(vars)[::-1]

    # reordenamos componentes y varianza
    components = U[:, idx]
    vars = vars[idx]

    return components, vars

  def fit(self, X):
    n, d = X.shape

    # Centramos datos
    self.means_ = np.mean(X, axis = 0)
    Xc = X - self.means_

    # asignamos la transpuesta de los datos centrados a Xtilde
    Xtilde = Xc.T

    # inicializamos con matriz aleatoria ortogonal de dxK
    U = sp.stats.ortho_group.rvs(dim = d)[:, :self.n_comp]

    vl = np.zeros(self.n_iter + 1)
    vl[0] = self.reconstruction_error(U, Xtilde)

    for i in range(self.n_iter):
      # calculamos Z a partir de U actual
      Ztilde = self.paso_E(U, Xtilde)

      # Actualizamos U con Z
      U = self.paso_M(Ztilde, Xtilde)

      # forzamos base ortonormal en U (ya no corresponde exactamente al
      # método original de Roweis)
      U = sp.linalg.orth(U)

      # compute reconstruction error
      vl[i + 1] = self.reconstruction_error(U, Xtilde)

    self.components_, self.vars_ = self.compute_components(U, Xtilde)

    return vl

  def transform(self, X):
    # regresa Z que es de nxK (en lugar de Ztilde)
    return (X - self.means_) @ self.components_

  def inverse_transform(self, Z):
    # regresa Z que es de nxd (en lugar de Xtilde)
    return Z @ self.components_.T + self.means_