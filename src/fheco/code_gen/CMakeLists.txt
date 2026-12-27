set(FHECO_SOURCE_FILES ${FHECO_SOURCE_FILES}
    ${CMAKE_CURRENT_LIST_DIR}/constants_file.cpp
    ${CMAKE_CURRENT_LIST_DIR}/gen_func.cpp
    ${CMAKE_CURRENT_LIST_DIR}/gen_func_lattigo.cpp
    ${CMAKE_CURRENT_LIST_DIR}/gen_func_heongpu.cpp
    ${CMAKE_CURRENT_LIST_DIR}/program_export.cpp
)

install(
    FILES
        ${CMAKE_CURRENT_LIST_DIR}/constants.hpp
        ${CMAKE_CURRENT_LIST_DIR}/constants_file.hpp
        ${CMAKE_CURRENT_LIST_DIR}/constants_lattigo.hpp
        ${CMAKE_CURRENT_LIST_DIR}/constants_heongpu.hpp
        ${CMAKE_CURRENT_LIST_DIR}/gen_func.hpp
        ${CMAKE_CURRENT_LIST_DIR}/gen_func_lattigo.hpp
        ${CMAKE_CURRENT_LIST_DIR}/gen_func_heongpu.hpp
        ${CMAKE_CURRENT_LIST_DIR}/program_export.hpp

    DESTINATION
        ${FHECO_INCLUDES_INSTALL_DIR}/code_gen
)

set(FHECO_SOURCE_FILES ${FHECO_SOURCE_FILES} PARENT_SCOPE)
