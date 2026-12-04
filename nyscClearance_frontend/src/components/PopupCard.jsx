import React, { useEffect, useId, useRef, useState } from 'react'
import api from '../api/axios'
import { apiErrorMessages } from '../utils/apiErrors'

export default function PopupCard({ children, className = 'dash-modal-card', onRequestError, error, ...props }){
  const owner = useId()
  const action = useRef(false)
  const timer = useRef(null)
  const errorCallback = useRef(onRequestError)
  const [messages, setMessages] = useState([])
  errorCallback.current = onRequestError

  useEffect(()=>{
    const requestInterceptor = api.interceptors.request.use((config)=>{
      if(action.current){
        config.popupErrorOwner = owner
        setMessages([])
      }
      return config
    })
    const responseInterceptor = api.interceptors.response.use((response)=>response, (failure)=>{
      if(failure?.config?.popupErrorOwner === owner){
        setMessages(apiErrorMessages(failure))
        errorCallback.current?.('error:request')
      }
      return Promise.reject(failure)
    })
    return ()=>{
      api.interceptors.request.eject(requestInterceptor)
      api.interceptors.response.eject(responseInterceptor)
      clearTimeout(timer.current)
    }
  }, [owner])

  function beginAction(){
    action.current = true
    clearTimeout(timer.current)
    timer.current = setTimeout(()=>{ action.current = false }, 0)
  }

  const visibleMessages = error ? [error] : messages
  const alert = visibleMessages.length > 0 && (
    <div className="alert alert-danger" role="alert" aria-live="polite">
      <div className="fw-semibold">Unable to complete this request</div>
      <ul className="mb-0 mt-1">
        {visibleMessages.map((message, index)=><li key={index}>{message}</li>)}
      </ul>
    </div>
  )

  return (
    <div {...props} className={className} onClickCapture={beginAction} onSubmitCapture={beginAction}>
      {React.Children.map(children, (child)=>{
        if(React.isValidElement(child) && /(?:dash-modal-body|card-body)/.test(child.props.className || '')){
          return React.cloneElement(child, {}, alert, child.props.children)
        }
        return child
      })}
    </div>
  )
}
