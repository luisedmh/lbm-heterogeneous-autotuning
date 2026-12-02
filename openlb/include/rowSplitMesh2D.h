/*  rowSplitMesh2D.h - Reparto heterogeneo CPU/GPU por filas para OpenLB 1.9
 *
 *  Parte del TFG "lbm-heterogeneous-autotuning".
 *
 *  QUE HACE
 *  --------
 *  Construye la malla (olb::Mesh, el "plano" del Paso 3 de un caso de OpenLB)
 *  cortando el dominio 2D en DOS bloques por filas (eje y), igual que hace
 *  nuestro solver CUDA+OpenMP:
 *
 *      y ^   +---------------------------+
 *        |   |  bloque 1: CPU            |  hostRows filas
 *        |   +---------------------------+  <- frontera
 *        |   |  bloque 0: GPU            |  acceleratorRows = round(f * filas)
 *        +---+---------------------------+--> x
 *
 *  y le dice a OpenLB que el bloque 0 se calcule en la GPU y el bloque 1 en
 *  la CPU. Despues, el resto de OpenLB (Paso 4 en adelante) crea cada bloque
 *  en su plataforma y se encarga de intercambiar la frontera entre ellos.
 *
 *  POR QUE NO SE MODIFICA OPENLB
 *  -----------------------------
 *  Todo se hace con la API publica de OpenLB 1.9:
 *    - CuboidDecomposition<T,2>(indicador, deltaX, 1)  -> un unico cuboide
 *    - CuboidDecomposition::splitFractional(0, 1, {f, 1-f}) -> corte en y
 *    - LoadBalancer<T>(size, loc, glob, rank, platform)   -> tablas a mano
 *    - Mesh<T,2>(unique_ptr<decomposition>, unique_ptr<balancer>)
 *
 *  DIFERENCIA CON EL REPARTO ORIGINAL DE OPENLB
 *  --------------------------------------------
 *  El constructor por defecto de Mesh usa HeuristicLoadBalancer, que reparte
 *  los cuboides entre PROCESOS MPI segun su tamano y nunca asigna plataforma:
 *  todos los bloques acaban en la plataforma por defecto (todo GPU o todo
 *  CPU). El balanceador heterogeneo oficial (HeterogeneousLoadBalancer) solo
 *  existe en 3D y usa una fraccion fija. Aqui la fraccion f es un parametro
 *  (GPU_ROW_FRACTION), y en el siguiente paso del TFG saldra de MEDIR la CPU y
 *  la GPU de la maquina, como en lbm_heterogeneo_auto.cu.
 *
 *  LIMITACION ACTUAL: un solo proceso (sin MPI). Los dos bloques viven en el
 *  mismo proceso; OpenLB lanza el trabajo de la GPU de forma asincrona y,
 *  mientras tanto, la CPU calcula su bloque con OpenMP.
 */

#ifndef TFG_ROW_SPLIT_MESH_2D_H
#define TFG_ROW_SPLIT_MESH_2D_H

#include <olb.h>

#include <cmath>
#include <map>
#include <memory>
#include <ostream>
#include <stdexcept>
#include <string>
#include <vector>

// -----------------------------------------------------------------------------
// Parametro nuevo para la libreta de parametros (ParametersD) del caso.
// Va en el namespace olb::parameters igual que los parametros propios de los
// ejemplos oficiales (p.ej. RADIUS_CYLINDER en examples/laminar/cylinder2d),
// asi se puede cambiar desde la linea de comandos: --GPU_ROW_FRACTION 0.66
// FIELD_BASE<1> = un unico numero (tipo T, double en nuestro caso).
// -----------------------------------------------------------------------------
namespace olb::parameters {

/// Fraccion de filas (eje y) que se calculan en la GPU, entre 0 y 1.
///   1.0 -> todo en la GPU (un solo bloque)
///   0.0 -> todo en la CPU (un solo bloque)
///   0.66 -> 66 % de las filas en la GPU, 34 % en la CPU
struct GPU_ROW_FRACTION : public descriptors::FIELD_BASE<1> { };

}

namespace tfg {

using olb::Platform;

/// Plataforma de OpenLB para la parte "CPU" del reparto: CPU_SISD con
/// OpenMP, lo mas parecido a nuestro bucle de CPU con OpenMP.
constexpr Platform hostPlatform()
{
  return Platform::CPU_SISD;
}

/// Plataforma de OpenLB para la parte "GPU" del reparto.
/// Si el ejecutable se compilo con CUDA (config gpu_hetero) es GPU_CUDA. Si
/// se compilo solo para CPU (config cpu), la misma que la parte CPU: asi se
/// puede comprobar en cualquier maquina que cortar en dos bloques no cambia
/// la solucion (ver la limitacion de OpenLB en createRowSplitMesh).
constexpr Platform acceleratorPlatform()
{
#if defined(PLATFORM_GPU_CUDA)
  return Platform::GPU_CUDA;
#else
  return hostPlatform();
#endif
}

/// Cuantas filas van a cada lado.
struct RowSplit {
  int totalRows;        ///< filas (nodos en y) del dominio completo
  int acceleratorRows;  ///< filas del bloque 0 (GPU), empezando por abajo
  int hostRows;         ///< filas del bloque 1 (CPU), encima del anterior
};

/// Convierte la fraccion en numero de filas. Si uno de los dos lados se queda
/// sin filas, no hay reparto: un unico bloque en el otro lado.
inline RowSplit computeRowSplit(int totalRows, double acceleratorFraction)
{
  if (!(acceleratorFraction >= 0. && acceleratorFraction <= 1.)) {
    throw std::invalid_argument("GPU_ROW_FRACTION tiene que estar entre 0 y 1 (vale "
                                + std::to_string(acceleratorFraction) + ")");
  }
  const int accelerator = static_cast<int>(std::lround(acceleratorFraction * totalRows));
  return RowSplit{totalRows, accelerator, totalRows - accelerator};
}

/// Construye la malla con el reparto por filas.
///
/// \param domain               forma del dominio (p.ej. IndicatorCuboid2D)
/// \param deltaX               distancia entre nodos [m]
/// \param acceleratorFraction  fraccion de filas para la GPU (0..1)
/// \return la malla lista para pasarsela al Case, como hace createMesh()
template <typename T>
olb::Mesh<T,2> createRowSplitMesh(olb::IndicatorF<T,2>& domain,
                                  T deltaX,
                                  T acceleratorFraction,
                                  Platform accelerator = acceleratorPlatform(),
                                  Platform host        = hostPlatform())
{
  if (olb::singleton::mpi().getSize() != 1) {
    throw std::runtime_error("createRowSplitMesh: de momento solo funciona con un proceso (sin mpirun)");
  }

  // Limitacion de OpenLB 1.9 (comprobada): dentro de un mismo proceso, un
  // bloque solo sabe copiar su frontera a un vecino de OTRA plataforma si uno
  // de los dos es una GPU (HeterogeneousCopyTask, en src/core/blockLattice.hh
  // y src/core/platform/gpu/cuda/communicator.hh). Entre dos plataformas de
  // CPU distintas (CPU_SISD y CPU_SIMD) usa HomogeneousCopyTask, que supone
  // que el vecino es de la MISMA plataforma, y el programa revienta
  // (segmentation fault al construir el SuperLattice).
  if (accelerator != host && olb::isPlatformCPU(accelerator) && olb::isPlatformCPU(host)) {
    throw std::invalid_argument(std::string("createRowSplitMesh: OpenLB no puede intercambiar fronteras entre ")
                                + olb::getName(accelerator) + " y " + olb::getName(host)
                                + " en el mismo proceso. Usa la misma plataforma de CPU en los dos bloques.");
  }

  // --- A. Un unico cuboide que cubre todo el dominio ---------------------------
  // Es lo mismo que hace el constructor por defecto de Mesh en el cavity2d
  // original con 1 proceso: CuboidDecomposition(indicador, deltaX, nC = 1).
  auto decomposition = std::make_unique<olb::CuboidDecomposition<T,2>>(domain, deltaX, 1);

  // --- B. Cortarlo por filas -----------------------------------------------------
  // getExtent()[1] = numero de nodos en y del cuboide (129 en el cavity2d).
  const RowSplit split = computeRowSplit(decomposition->get(0).getExtent()[1],
                                         acceleratorFraction);

  // Plataforma de cada cuboide, por numero global de cuboide
  std::map<int,Platform> platform;

  if (split.acceleratorRows > 0 && split.hostRows > 0) {
    // splitFractional(iC=0, iD=1 (eje y), fracciones): sustituye el cuboide 0
    // por dos cuboides apilados en y. El primero empieza en el origen (abajo)
    // y tiene acceleratorRows filas; el segundo, el resto.
    // Pasamos las fracciones ya redondeadas a filas enteras, para que el
    // redondeo de OpenLB no cambie el numero de filas que hemos calculado.
    decomposition->splitFractional(0, 1, {
      T(split.acceleratorRows) / T(split.totalRows),
      T(split.hostRows)        / T(split.totalRows)
    });

    // Comprobacion: el corte tiene que ser exactamente el pedido
    if (decomposition->size() != 2
        || decomposition->get(0).getExtent()[1] != split.acceleratorRows
        || decomposition->get(1).getExtent()[1] != split.hostRows) {
      throw std::runtime_error("createRowSplitMesh: splitFractional no ha dado el corte esperado");
    }

    // El bloque de la GPU es el 0 A PROPOSITO: OpenLB recorre los bloques en
    // orden (SuperLattice::collide, bucle "for iC"). El bloque de GPU solo
    // LANZA su trabajo (asincrono) y vuelve enseguida; despues el de CPU
    // calcula mientras la GPU sigue trabajando. Si la CPU fuese la primera,
    // la GPU no empezaria hasta que la CPU acabase.
    platform[0] = accelerator;
    platform[1] = host;
  } else {
    // Sin reparto: un solo cuboide, entero en un lado
    platform[0] = (split.acceleratorRows > 0) ? accelerator : host;
  }

  // --- C. Tablas del balanceador (las del Paso 3) ---------------------------------
  // Con un solo proceso todos los cuboides son locales: numero local = global
  // y todos los calcula el proceso (rank) 0. Lo unico que aportamos es la
  // tabla de plataformas, que el HeuristicLoadBalancer deja vacia.
  const int nCuboids = decomposition->size();
  std::map<int,int> loc;    // global -> local
  std::vector<int>  glob;   // local  -> global
  std::map<int,int> rank;   // global -> proceso
  for (int iC = 0; iC < nCuboids; ++iC) {
    glob.push_back(iC);
    loc[iC]  = iC;
    rank[iC] = 0;
  }
  auto balancer = std::make_unique<olb::LoadBalancer<T>>(nCuboids, loc, glob, rank, platform);

  // --- D. La malla: segundo constructor de Mesh (piezas hechas por nosotros) ----
  return olb::Mesh<T,2>(std::move(decomposition), std::move(balancer));
}

/// Imprime el reparto tal y como ha quedado en la malla: un renglon por bloque
/// con su plataforma, su primera fila y su numero de filas.
template <typename T>
void printRowSplit(olb::Mesh<T,2>& mesh, std::ostream& out)
{
  auto& decomposition = mesh.getCuboidDecomposition();
  auto& balancer      = mesh.getLoadBalancer();
  const T deltaX      = decomposition.get(0).getDeltaR();
  const T originY     = decomposition.getMotherCuboid().getOrigin()[1];

  int totalRows = 0;
  for (int iC = 0; iC < decomposition.size(); ++iC) {
    totalRows += decomposition.get(iC).getExtent()[1];
  }

  out << "[RowSplit] bloques=" << decomposition.size() << "; filas totales=" << totalRows << std::endl;
  for (int iC = 0; iC < decomposition.size(); ++iC) {
    const auto& cuboid = decomposition.get(iC);
    const int firstRow = static_cast<int>(std::lround((cuboid.getOrigin()[1] - originY) / deltaX));
    const int rows     = cuboid.getExtent()[1];
    out << "[RowSplit]   bloque " << iC
        << ": plataforma=" << olb::getName(balancer.platform(balancer.loc(iC)))
        << "; filas " << firstRow << ".." << (firstRow + rows - 1)
        << " (" << rows << ", " << (100. * rows / totalRows) << " %)"
        << "; nodos=" << cuboid.getExtent()[0] << "x" << rows
        << std::endl;
  }
}

}

#endif
